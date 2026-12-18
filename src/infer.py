"""
Inference & Defect Localization script for Fabric-AOI.

Computes reconstruction anomaly map combining (1 - local SSIM) and pixel L1 error,
applies calibrated thresholding + morphological filtering + contour extraction,
and exports 4-panel visual comparisons:
  [Original] | [Reconstructed] | [Anomaly Heatmap] | [Detected Bounding Boxes & Contours]

Usage:
  Single image / folder:
    python src/infer.py --checkpoint outputs/checkpoints/fabric_res_ae_best.pt --input data/samples/ --output-dir outputs/results
  Smoke test on synthetic defect samples:
    python src/infer.py --checkpoint outputs/checkpoints/smoke_test_best.pt --smoke-test --output-dir outputs/results
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import generate_synthetic_fabric_splits
from src.models.fabric_net import FabricResAutoencoder, compute_ssim_map


@dataclass
class DetectionOutput:
    name: str
    is_defect: bool
    anomaly_score: float
    pixel_threshold: float
    bboxes: List[Tuple[int, int, int, int]]   # (x, y, w, h)
    defect_area_px: int
    inference_ms: float
    original_rgb: np.ndarray
    reconstructed_rgb: np.ndarray
    anomaly_map: np.ndarray
    binary_mask: np.ndarray
    overlay_rgb: np.ndarray


class FabricAnomalyInspector:
    """Runs reconstruction-based defect detection and renders 4-panel AOI diagnostics."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "auto",
        threshold_override: Optional[float] = None,
    ) -> None:
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else torch.device(device)
        )
        ckpt = torch.load(str(checkpoint_path), map_location=self.device, weights_only=False)
        mcfg = ckpt["model_config"]
        self.patch_size = int(mcfg.get("patch_size", 256))
        self.in_channels = int(mcfg.get("in_channels", 3))

        self.model = FabricResAutoencoder(
            in_channels=self.in_channels,
            base_channels=int(mcfg.get("base_channels", 32)),
            bottleneck_channels=int(mcfg.get("bottleneck_channels", 128)),
            latent_dropout=float(mcfg.get("latent_dropout", 0.10)),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.inf_cfg = ckpt.get("inference_config", {})
        self.loss_cfg = ckpt.get("loss_config", {})
        self.calibration = ckpt.get("calibration", {})

        self.ssim_w = float(self.inf_cfg.get("ssim_map_weight", 0.65))
        self.l1_w = float(self.inf_cfg.get("l1_map_weight", 0.35))
        self.blur_sigma = float(self.inf_cfg.get("gaussian_blur_sigma", 2.5))
        self.baseline_percentile = float(self.inf_cfg.get("baseline_percentile", 35.0))
        self.win_size = int(self.loss_cfg.get("ssim_window_size", 11))
        self.min_defect_area = int(self.inf_cfg.get("min_defect_area", 45))
        self.morph_k = int(self.inf_cfg.get("morph_kernel_size", 5))
        self.pixel_threshold = (
            float(threshold_override)
            if threshold_override is not None
            else float(self.calibration.get("pixel_threshold", 0.12))
        )

    def _preprocess(self, img_rgb: np.ndarray) -> Tuple[np.ndarray, torch.Tensor]:
        if img_rgb.ndim == 2:
            img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
        if img_rgb.shape[0] != self.patch_size or img_rgb.shape[1] != self.patch_size:
            img_rgb = cv2.resize(img_rgb, (self.patch_size, self.patch_size), interpolation=cv2.INTER_AREA)

        if self.in_channels == 1:
            inp_arr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            tensor = torch.from_numpy(inp_arr[None, None, ...]).float().to(self.device)
        else:
            inp_arr = img_rgb.astype(np.float32) / 255.0
            tensor = torch.from_numpy(inp_arr.transpose(2, 0, 1)[None, ...]).float().to(self.device)
        return img_rgb, tensor

    @torch.no_grad()
    def inspect(self, img_rgb: np.ndarray, name: str = "sample") -> DetectionOutput:
        orig_rgb, x = self._preprocess(img_rgb)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        recon = self.model(x)
        l1_map = torch.abs(recon - x).mean(dim=1, keepdim=True)
        ssim_map = compute_ssim_map(recon, x, window_size=self.win_size)
        raw_amap = (self.ssim_w * (1.0 - ssim_map) + self.l1_w * l1_map).squeeze().cpu().numpy().astype(np.float32)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Smooth anomaly map, subtract per-patch weave floor, and clear narrow padding border
        ksize = max(3, int(round(self.blur_sigma * 4)) | 1)
        amap = cv2.GaussianBlur(raw_amap, (ksize, ksize), self.blur_sigma)
        margin = 6
        inner = amap[margin:-margin, margin:-margin]
        if self.baseline_percentile > 0:
            baseline = float(np.percentile(inner, self.baseline_percentile))
            amap = np.clip(amap - baseline, 0.0, None)
        amap[:margin, :] = 0.0
        amap[-margin:, :] = 0.0
        amap[:, :margin] = 0.0
        amap[:, -margin:] = 0.0

        recon_np = recon.squeeze(0).cpu().numpy()
        if recon_np.shape[0] == 1:
            recon_u8 = np.clip(recon_np[0] * 255.0, 0, 255).astype(np.uint8)
            recon_rgb = cv2.cvtColor(recon_u8, cv2.COLOR_GRAY2RGB)
        else:
            recon_rgb = np.clip(recon_np.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)

        # Thresholding + Morphological denoising (Opening removes speckles, Closing connects fragments)
        raw_bin = (amap >= self.pixel_threshold).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.morph_k, self.morph_k))
        cleaned = cv2.morphologyEx(raw_bin, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filtered_mask = np.zeros_like(cleaned)
        bboxes: List[Tuple[int, int, int, int]] = []
        total_area = 0

        overlay = orig_rgb.copy()
        for cnt in contours:
            area = int(cv2.contourArea(cnt))
            if area < self.min_defect_area:
                continue
            x0, y0, bw, bh = cv2.boundingRect(cnt)
            bboxes.append((x0, y0, bw, bh))
            total_area += area
            cv2.drawContours(filtered_mask, [cnt], -1, 255, thickness=-1)
            cv2.drawContours(overlay, [cnt], -1, (56, 189, 248), thickness=1)
            cv2.rectangle(overlay, (x0, y0), (x0 + bw, y0 + bh), (239, 68, 68), thickness=2)

        # Blend translucent red highlight inside detected defect mask
        if total_area > 0:
            tint = overlay.copy()
            tint[filtered_mask > 0] = (239, 68, 68)
            overlay = cv2.addWeighted(overlay, 0.78, tint, 0.22, 0)

        anomaly_score = float(np.percentile(amap[margin:-margin, margin:-margin], 99.8))
        is_defect = len(bboxes) > 0

        return DetectionOutput(
            name=name,
            is_defect=is_defect,
            anomaly_score=round(anomaly_score, 4),
            pixel_threshold=round(self.pixel_threshold, 4),
            bboxes=bboxes,
            defect_area_px=total_area,
            inference_ms=round(elapsed_ms, 2),
            original_rgb=orig_rgb,
            reconstructed_rgb=recon_rgb,
            anomaly_map=amap,
            binary_mask=filtered_mask,
            overlay_rgb=overlay,
        )

    @staticmethod
    def save_4panel_result(
        det: DetectionOutput,
        save_path: str | Path,
        gt_mask: Optional[np.ndarray] = None,
    ) -> None:
        """
        Save 4-panel inspection image:
          [Original] | [Reconstructed] | [Anomaly Heatmap] | [Bounding Box / Contour Overlay]
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(1, 4, figsize=(16.8, 4.5), dpi=140)
        fig.patch.set_facecolor("#0f172a")

        status_text = f"DEFECT ({len(det.bboxes)} box)" if det.is_defect else "OK (NORMAL)"
        status_color = "#f87171" if det.is_defect else "#34d399"
        gt_note = ""
        if gt_mask is not None and gt_mask.max() > 0:
            pred_b = det.binary_mask > 0
            gt_b = gt_mask > 0
            inter = int(np.logical_and(pred_b, gt_b).sum())
            union = int(np.logical_or(pred_b, gt_b).sum())
            iou = inter / max(1, union)
            gt_note = f"  |  Mask IoU: {iou:.2f}"

        fig.suptitle(
            f"Fabric-AOI Inspection: {det.name}   |   Status: {status_text}   |   "
            f"Score: {det.anomaly_score:.4f} (Thr: {det.pixel_threshold:.4f})   |   "
            f"Latency: {det.inference_ms:.2f} ms{gt_note}",
            color=status_color,
            fontsize=11.5,
            fontweight="bold",
            y=0.98,
        )

        # Panel 1: Original
        axes[0].imshow(det.original_rgb)
        axes[0].set_title("1. Ảnh gốc (Original)", color="white", fontsize=10.5, fontweight="bold")
        axes[0].axis("off")

        # Panel 2: Reconstructed
        axes[1].imshow(det.reconstructed_rgb)
        axes[1].set_title("2. Ảnh tái tạo (Reconstructed)", color="white", fontsize=10.5, fontweight="bold")
        axes[1].axis("off")

        # Panel 3: Anomaly Heatmap
        vmax = max(det.pixel_threshold * 2.2, float(det.anomaly_map.max()), 0.15)
        im = axes[2].imshow(det.anomaly_map, cmap="inferno", vmin=0.0, vmax=vmax)
        axes[2].set_title("3. Heatmap lỗi (Anomaly Map)", color="white", fontsize=10.5, fontweight="bold")
        axes[2].axis("off")
        cbar = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.03)
        cbar.ax.tick_params(colors="#cbd5e1", labelsize=8)

        # Panel 4: Detection Overlay (+ optional dashed green GT contour)
        overlay_vis = det.overlay_rgb.copy()
        if gt_mask is not None and gt_mask.max() > 0:
            gt_cnts, _ = cv2.findContours((gt_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay_vis, gt_cnts, -1, (52, 211, 153), thickness=1)
        axes[3].imshow(overlay_vis)
        title_4 = "4. Khoanh vùng lỗi (Red=Pred, Green=GT)" if (gt_mask is not None and gt_mask.max() > 0) else "4. Khoanh vùng lỗi (Detection)"
        axes[3].set_title(title_4, color="white", fontsize=10.5, fontweight="bold")
        axes[3].axis("off")

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(save_path, dpi=145, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fabric-AOI inference and export 4-panel defect visualizations.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained .pt checkpoint.")
    parser.add_argument("--input", type=str, default=None, help="Path to image or folder of images.")
    parser.add_argument("--output-dir", type=str, default="outputs/results", help="Directory to save detect_*.png.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional pixel anomaly threshold override.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--smoke-test", action="store_true", help="Run on synthetic defect samples.")
    parser.add_argument("--max-images", type=int, default=10)
    args = parser.parse_args()

    inspector = FabricAnomalyInspector(args.checkpoint, device=args.device, threshold_override=args.threshold)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items: List[Tuple[str, np.ndarray, Optional[np.ndarray]]] = []
    if args.smoke_test:
        _, _, defect_items = generate_synthetic_fabric_splits(num_train=4, num_val=2, num_defect=3, seed=99)
        for d in defect_items:
            items.append((d["name"], d["image"], d["mask"]))
    else:
        if not args.input:
            raise ValueError("Specify `--input <image_or_folder>` or pass `--smoke-test`.")
        inp_path = Path(args.input)
        paths = [inp_path] if inp_path.is_file() else sorted(
            [p for p in inp_path.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"} and not p.stem.endswith("_mask")]
        )
        for p in paths[: args.max_images]:
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mask_p = p.with_name(f"{p.stem}_mask.png")
            gt = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE) if mask_p.exists() else None
            items.append((p.stem, rgb, gt))

    # Warmup pass for fair latency measurement
    if items:
        _ = inspector.inspect(items[0][1], name="warmup")

    latencies: List[float] = []
    results_meta: List[Dict] = []
    prefix = "smoke_detect" if args.smoke_test else "detect"

    for idx, (name, rgb, gt) in enumerate(items, start=1):
        det = inspector.inspect(rgb, name=name)
        latencies.append(det.inference_ms)
        out_file = out_dir / f"{prefix}_{idx:02d}_{name}.png"
        inspector.save_4panel_result(det, out_file, gt_mask=gt)
        results_meta.append(
            {
                "name": name,
                "output_file": str(out_file),
                "is_defect": det.is_defect,
                "anomaly_score": det.anomaly_score,
                "num_boxes": len(det.bboxes),
                "defect_area_px": det.defect_area_px,
                "inference_ms": det.inference_ms,
            }
        )
        print(
            f"[{idx:02d}] {name:24s} | Defect={str(det.is_defect):5s} | "
            f"Score={det.anomaly_score:.4f} | Boxes={len(det.bboxes)} | {det.inference_ms:.2f} ms -> {out_file}"
        )

    if latencies:
        avg_ms = float(np.mean(latencies))
        print(f"[SUMMARY] Processed {len(items)} images | Avg inference: {avg_ms:.2f} ms/image ({1000.0 / max(avg_ms, 1e-3):.1f} FPS)")
        summary_path = out_dir / ("smoke_infer_summary.json" if args.smoke_test else "infer_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump({"avg_inference_ms": round(avg_ms, 3), "results": results_meta}, f, indent=2)


if __name__ == "__main__":
    main()
