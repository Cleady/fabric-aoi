"""
Standalone training script for Fabric-AOI (supports local CPU/GPU smoke-test and Kaggle GPU).

Features:
  - Builds custom FabricResAutoencoder from scratch (zero pre-trained weights).
  - Trains with L1 + (1 - SSIM) loss, AdamW, CosineAnnealingLR, gradient clipping, and AMP.
  - Logs per-epoch metrics to `logs/training_log.csv`.
  - Calibrates pixel/image anomaly thresholds on held-out normal validation patches.
  - Saves best checkpoint (`outputs/checkpoints/fabric_res_ae_best.pt`) and loss chart (`outputs/results/loss_curve.png`).

Usage:
  Local smoke test:  python src/train.py --smoke-test
  Full training:     python src/train.py --config configs/train_config.yaml --data-dir data/raw/aitex
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

# Ensure project root is importable when invoked as `python src/train.py`
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import (
    build_dataloaders,
    extract_aitex_splits,
    extract_mvtec_splits,
    generate_synthetic_fabric_splits,
)
from src.models.fabric_net import (
    FabricReconstructionLoss,
    FabricResAutoencoder,
    compute_ssim_map,
    count_parameters,
)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_anomaly_map_batch(
    recon: torch.Tensor,
    target: torch.Tensor,
    ssim_weight: float = 0.65,
    l1_weight: float = 0.35,
    window_size: int = 11,
    blur_sigma: float = 2.5,
    baseline_percentile: float = 35.0,
    border_margin: int = 6,
) -> np.ndarray:
    """
    Compute baseline-normalized excess per-pixel anomaly maps (B, H, W) combining
    (1 - SSIM_map) and L1 residual. Subtracting the per-patch 35th percentile removes
    weave-specific healthy texture floors across multi-fabric datasets (like AITEX).
    """
    l1_map = torch.abs(recon - target).mean(dim=1, keepdim=True)
    ssim_map = compute_ssim_map(recon, target, window_size=window_size)
    dssim_map = 1.0 - ssim_map
    combined = (ssim_weight * dssim_map + l1_weight * l1_map).squeeze(1).detach().cpu().numpy()

    ksize = max(3, int(round(blur_sigma * 4)) | 1)
    smoothed = np.empty_like(combined, dtype=np.float32)
    for i in range(combined.shape[0]):
        amap = cv2.GaussianBlur(combined[i].astype(np.float32), (ksize, ksize), blur_sigma)
        inner = amap[border_margin:-border_margin, border_margin:-border_margin] if border_margin > 0 else amap
        baseline = float(np.percentile(inner, baseline_percentile)) if baseline_percentile > 0 else 0.0
        amap = np.clip(amap - baseline, 0.0, None)
        if border_margin > 0:
            amap[:border_margin, :] = 0.0
            amap[-border_margin:, :] = 0.0
            amap[:, :border_margin] = 0.0
            amap[:, -border_margin:] = 0.0
        smoothed[i] = amap
    return smoothed


@torch.no_grad()
def calibrate_normal_threshold(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    cfg: Dict,
) -> Dict[str, float]:
    """Estimate normal excess-anomaly distribution on validation defect-free patches."""
    model.eval()
    inf_cfg = cfg.get("inference", {})
    ssim_w = float(inf_cfg.get("ssim_map_weight", 0.65))
    l1_w = float(inf_cfg.get("l1_map_weight", 0.35))
    blur_sigma = float(inf_cfg.get("gaussian_blur_sigma", 2.5))
    base_pct = float(inf_cfg.get("baseline_percentile", 35.0))
    win_size = int(cfg["loss"].get("ssim_window_size", 11))
    std_k = float(inf_cfg.get("threshold_std_k", 4.5))
    pct = float(inf_cfg.get("threshold_percentile", 99.5))

    pixel_scores: List[np.ndarray] = []
    img_max_scores: List[float] = []

    for inp, target in val_loader:
        inp = inp.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        recon = model(inp)
        amaps = compute_anomaly_map_batch(
            recon,
            target,
            ssim_weight=ssim_w,
            l1_weight=l1_w,
            window_size=win_size,
            blur_sigma=blur_sigma,
            baseline_percentile=base_pct,
        )
        for amap in amaps:
            # Exclude zeroed border margin
            inner = amap[6:-6, 6:-6]
            pixel_scores.append(inner.reshape(-1)[::4])  # subsample for compact quantile calc
            img_max_scores.append(float(np.percentile(inner, 99.8)))

    all_px = np.concatenate(pixel_scores) if pixel_scores else np.array([0.1], dtype=np.float32)
    px_mean = float(np.mean(all_px))
    px_std = float(np.std(all_px))
    px_quantile = float(np.percentile(all_px, pct))
    px_thresh = max(px_mean + std_k * px_std, px_quantile)

    img_arr = np.array(img_max_scores, dtype=np.float32)
    img_mean = float(np.mean(img_arr))
    img_std = float(np.std(img_arr))
    img_thresh = float(max(img_mean + 2.5 * img_std, np.percentile(img_arr, 95.0)))

    return {
        "pixel_mean": round(px_mean, 6),
        "pixel_std": round(px_std, 6),
        "pixel_threshold": round(px_thresh, 6),
        "image_mean": round(img_mean, 6),
        "image_std": round(img_std, 6),
        "image_threshold": round(img_thresh, 6),
    }


def plot_training_curves(history: List[Dict], save_path: Path) -> None:
    """Export clean 2-panel loss and SSIM/PSNR progression chart."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_l1 = [h["val_l1"] for h in history]
    val_ssim = [h["val_ssim"] for h in history]
    val_psnr = [h["val_psnr"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=140)
    fig.patch.set_facecolor("#0f172a")

    ax0 = axes[0]
    ax0.set_facecolor("#1e293b")
    ax0.plot(epochs, train_loss, color="#38bdf8", lw=2.2, label="Train Loss (L1 + 1-SSIM)")
    ax0.plot(epochs, val_loss, color="#fb923c", lw=2.2, label="Val Loss (L1 + 1-SSIM)")
    ax0.plot(epochs, val_l1, color="#a78bfa", lw=1.6, ls="--", label="Val L1 Loss")
    ax0.set_title("Reconstruction Loss Curves", color="white", fontsize=12, fontweight="bold", pad=10)
    ax0.set_xlabel("Epoch", color="#cbd5e1")
    ax0.set_ylabel("Loss", color="#cbd5e1")
    ax0.tick_params(colors="#cbd5e1")
    ax0.grid(color="#334155", ls=":", alpha=0.6)
    for sp in ax0.spines.values():
        sp.set_color("#475569")
    ax0.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="white", fontsize=9)

    ax1 = axes[1]
    ax1.set_facecolor("#1e293b")
    l1 = ax1.plot(epochs, val_ssim, color="#34d399", lw=2.2, label="Val SSIM (↑)")
    ax1.set_title("Validation Structural Quality (SSIM & PSNR)", color="white", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Epoch", color="#cbd5e1")
    ax1.set_ylabel("SSIM", color="#34d399")
    ax1.tick_params(axis="x", colors="#cbd5e1")
    ax1.tick_params(axis="y", colors="#34d399")
    ax1.grid(color="#334155", ls=":", alpha=0.6)
    for sp in ax1.spines.values():
        sp.set_color("#475569")

    ax1_r = ax1.twinx()
    l2 = ax1_r.plot(epochs, val_psnr, color="#f472b6", lw=2.0, ls="-.", label="Val PSNR dB (↑)")
    ax1_r.set_ylabel("PSNR (dB)", color="#f472b6")
    ax1_r.tick_params(axis="y", colors="#f472b6")
    for sp in ax1_r.spines.values():
        sp.set_color("#475569")

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="lower right", facecolor="#0f172a", edgecolor="#475569", labelcolor="white", fontsize=9)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def train_model(cfg: Dict, data_dir: Path | None = None, smoke_test: bool = False, device_arg: str = "auto") -> Dict:
    seed = int(cfg["project"].get("seed", 42))
    seed_everything(seed)

    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    in_channels = int(cfg["data"].get("in_channels", 3))
    patch_size = int(cfg["data"].get("patch_size", 256))
    stride = int(cfg["data"].get("patch_stride", 192))
    min_std = float(cfg["data"].get("min_patch_std", 3.0))
    val_split = float(cfg["data"].get("val_split", 0.15))

    if smoke_test:
        print("[SMOKE-TEST] Generating synthetic plain-woven fabric dataset (64 train / 16 val patches)...")
        cfg = yaml.safe_load(yaml.safe_dump(cfg))  # deep copy
        cfg["training"]["epochs"] = min(2, int(cfg["training"].get("epochs", 2)))
        cfg["training"]["batch_size"] = 8
        cfg["data"]["num_workers"] = 0
        train_patches, val_patches, defect_items = generate_synthetic_fabric_splits(
            num_train=64, num_val=16, num_defect=4, patch_size=patch_size, in_channels=in_channels, seed=seed
        )
    else:
        ds_dir = data_dir or Path(cfg["data"]["raw_dir"])
        ds_type = cfg["data"].get("dataset_type", "aitex").lower()
        print(f"[DATA] Loading dataset `{ds_type}` from: {ds_dir}")
        if ds_type == "aitex":
            train_patches, val_patches, defect_items = extract_aitex_splits(
                ds_dir,
                patch_size=patch_size,
                stride=stride,
                min_std=min_std,
                in_channels=in_channels,
                val_split=val_split,
                seed=seed,
            )
        elif ds_type == "mvtec":
            train_patches, val_patches, defect_items = extract_mvtec_splits(
                ds_dir,
                category=cfg["data"].get("mvtec_category", "carpet"),
                patch_size=patch_size,
                in_channels=in_channels,
                val_split=val_split,
                seed=seed,
            )
        else:
            raise ValueError(f"Unsupported dataset_type: {ds_type}")

    print(
        f"[DATA] Loaded {len(train_patches)} train normal patches | "
        f"{len(val_patches)} val normal patches | {len(defect_items)} defect test patches"
    )
    train_loader, val_loader = build_dataloaders(train_patches, val_patches, cfg)

    model_cfg = cfg["model"]
    model = FabricResAutoencoder(
        in_channels=in_channels,
        base_channels=int(model_cfg.get("base_channels", 32)),
        bottleneck_channels=int(model_cfg.get("bottleneck_channels", 128)),
        latent_dropout=float(model_cfg.get("latent_dropout", 0.10)),
    ).to(device)

    total_params, trainable_params = count_parameters(model)
    print(f"[MODEL] FabricResAutoencoder | Device: {device} | Params: {total_params:,} ({trainable_params:,} trainable)")

    loss_cfg = cfg["loss"]
    criterion = FabricReconstructionLoss(
        l1_weight=float(loss_cfg.get("l1_weight", 0.5)),
        ssim_weight=float(loss_cfg.get("ssim_weight", 0.5)),
        window_size=int(loss_cfg.get("ssim_window_size", 11)),
        in_channels=in_channels,
    ).to(device)

    train_cfg = cfg["training"]
    epochs = int(train_cfg.get("epochs", 45))
    lr = float(train_cfg.get("learning_rate", 1e-3))
    min_lr = float(train_cfg.get("min_lr", 1e-5))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    use_amp = bool(train_cfg.get("mixed_precision", True)) and device.type == "cuda"
    patience = int(train_cfg.get("early_stopping_patience", 12))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=min_lr)
    scaler = GradScaler("cuda", enabled=use_amp)

    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    logs_dir = Path(cfg["paths"]["logs_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    ckpt_name = "smoke_test_best.pt" if smoke_test else cfg["paths"].get("best_model_name", "fabric_res_ae_best.pt")
    best_ckpt_path = ckpt_dir / ckpt_name
    log_csv_path = logs_dir / ("smoke_training_log.csv" if smoke_test else "training_log.csv")
    loss_plot_path = results_dir / ("smoke_loss_curve.png" if smoke_test else "loss_curve.png")

    history: List[Dict] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_loss_sum, tr_l1_sum, tr_ssim_sum, tr_batches = 0.0, 0.0, 0.0, 0

        for inp, target in train_loader:
            inp = inp.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type=device.type, enabled=use_amp):
                recon = model(inp)
                loss, m = criterion(recon, target)

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += m["loss"]
            tr_l1_sum += m["l1"]
            tr_ssim_sum += m["ssim"]
            tr_batches += 1

        # Validation on clean held-out defect-free patches
        model.eval()
        va_loss_sum, va_l1_sum, va_ssim_sum, va_psnr_sum, va_batches = 0.0, 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for inp, target in val_loader:
                inp = inp.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                with autocast(device_type=device.type, enabled=use_amp):
                    recon = model(inp)
                    _, m = criterion(recon, target)
                va_loss_sum += m["loss"]
                va_l1_sum += m["l1"]
                va_ssim_sum += m["ssim"]
                va_psnr_sum += m["psnr"]
                va_batches += 1

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss_sum / max(1, tr_batches), 6),
            "train_l1": round(tr_l1_sum / max(1, tr_batches), 6),
            "train_ssim": round(tr_ssim_sum / max(1, tr_batches), 6),
            "val_loss": round(va_loss_sum / max(1, va_batches), 6),
            "val_l1": round(va_l1_sum / max(1, va_batches), 6),
            "val_ssim": round(va_ssim_sum / max(1, va_batches), 6),
            "val_psnr": round(va_psnr_sum / max(1, va_batches), 4),
            "lr": round(current_lr, 8),
            "epoch_time_sec": round(ep_sec, 2),
        }
        history.append(row)

        improved = row["val_loss"] < best_val_loss
        if improved:
            best_val_loss = row["val_loss"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        marker = " *BEST*" if improved else ""
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"TrainLoss={row['train_loss']:.4f} (SSIM={row['train_ssim']:.4f}) | "
            f"ValLoss={row['val_loss']:.4f} (L1={row['val_l1']:.4f}, SSIM={row['val_ssim']:.4f}, PSNR={row['val_psnr']:.2f}dB) | "
            f"LR={current_lr:.2e} | {ep_sec:.1f}s{marker}"
        )

        if not smoke_test and no_improve >= patience:
            print(f"[EARLY-STOP] No validation improvement for {patience} epochs. Stopping at epoch {epoch}.")
            break

    total_train_sec = time.perf_counter() - t_start

    # Restore best weights & calibrate anomaly threshold on held-out validation patches
    if best_state is not None:
        model.load_state_dict(best_state)
    calibration = calibrate_normal_threshold(model, val_loader, device, cfg)
    print(f"[CALIBRATION] Normal val stats: {calibration}")

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "in_channels": in_channels,
            "base_channels": int(model_cfg.get("base_channels", 32)),
            "bottleneck_channels": int(model_cfg.get("bottleneck_channels", 128)),
            "latent_dropout": float(model_cfg.get("latent_dropout", 0.10)),
            "patch_size": patch_size,
        },
        "inference_config": cfg.get("inference", {}),
        "loss_config": cfg.get("loss", {}),
        "calibration": calibration,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "param_count": total_params,
        "total_train_sec": round(total_train_sec, 2),
    }
    torch.save(checkpoint, best_ckpt_path)
    print(f"[SAVED] Checkpoint -> {best_ckpt_path}")

    # Write CSV training log
    fieldnames = list(history[0].keys())
    with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
    print(f"[SAVED] Training log -> {log_csv_path}")

    plot_training_curves(history, loss_plot_path)
    print(f"[SAVED] Loss curve -> {loss_plot_path}")

    return {
        "checkpoint_path": str(best_ckpt_path),
        "log_csv_path": str(log_csv_path),
        "loss_plot_path": str(loss_plot_path),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "total_train_sec": round(total_train_sec, 2),
        "param_count": total_params,
        "calibration": calibration,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom Fabric-AOI Autoencoder from scratch.")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    parser.add_argument("--data-dir", type=str, default=None, help="Override dataset root directory.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--smoke-test", action="store_true", help="Run quick 2-epoch local smoke test.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size

    data_dir = Path(args.data_dir) if args.data_dir else None
    summary = train_model(cfg, data_dir=data_dir, smoke_test=args.smoke_test, device_arg=args.device)
    print(
        f"[DONE] Best Epoch={summary['best_epoch']} | Best ValLoss={summary['best_val_loss']:.4f} | "
        f"Elapsed={summary['total_train_sec']:.1f}s"
    )


if __name__ == "__main__":
    main()
