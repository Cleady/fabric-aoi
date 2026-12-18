"""
PyTorch Dataset & DataLoader utilities for Fabric-AOI.

Supports:
  1. AITEX Fabric Image Database (4096x256 strips -> 256x256 patches with leak-free
     image-level train/val splitting, plus mask-centered defect patches for evaluation).
  2. MVTec AD texture subsets (e.g., carpet, grid).
  3. Generic folder of fabric images.
  4. Synthetic plain-woven fabric dataset for instant local CPU/GPU smoke-tests.

Includes light fabric-safe augmentations and self-supervised pseudo-defect corruption
(synthetic yarn breaks, stains, cutouts) applied ONLY to the network input while the
target remains the clean normal patch.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _load_image(path: Path, in_channels: int = 3) -> np.ndarray:
    flag = cv2.IMREAD_COLOR if in_channels == 3 else cv2.IMREAD_GRAYSCALE
    img = cv2.imread(str(path), flag)
    if img is None:
        raise FileNotFoundError(f"Failed to load image: {path}")
    if in_channels == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def _slice_patches(
    image: np.ndarray,
    patch_size: int = 256,
    stride: int = 192,
    min_std: float = 3.0,
) -> List[np.ndarray]:
    """Slice a fabric strip or large image into (patch_size x patch_size) patches."""
    h, w = image.shape[:2]
    if h < patch_size or w < patch_size:
        resized = cv2.resize(image, (max(w, patch_size), max(h, patch_size)), interpolation=cv2.INTER_AREA)
        image = resized
        h, w = image.shape[:2]

    ys = list(range(0, max(1, h - patch_size + 1), stride))
    if ys[-1] != h - patch_size:
        ys.append(h - patch_size)

    xs = list(range(0, max(1, w - patch_size + 1), stride))
    if xs[-1] != w - patch_size:
        xs.append(w - patch_size)

    patches: List[np.ndarray] = []
    for y in ys:
        for x in xs:
            crop = image[y : y + patch_size, x : x + patch_size]
            if float(crop.std()) >= min_std:
                patches.append(crop)
    return patches


def inject_pseudo_defect(img_f32: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Inject realistic synthetic fabric defects into a normalized [0, 1] patch copy
    (broken yarn line, oil stain blob, or local fiber smudge) for denoising/inpainting training.
    """
    corrupted = img_f32.copy()
    h, w = corrupted.shape[:2]
    mode = int(rng.integers(0, 4))

    if mode == 0:
        # Broken yarn / missing pick / weft crack line (thin to medium)
        n_lines = int(rng.integers(1, 3))
        for _ in range(n_lines):
            vertical = bool(rng.integers(0, 2))
            if vertical:
                x = int(rng.integers(16, w - 16))
                y1 = int(rng.integers(8, h // 2))
                y2 = int(rng.integers(y1 + 24, min(h - 8, y1 + 160)))
                pt1, pt2 = (x, y1), (x + int(rng.integers(-6, 7)), y2)
            else:
                y = int(rng.integers(16, h - 16))
                x1 = int(rng.integers(8, w // 2))
                x2 = int(rng.integers(x1 + 24, min(w - 8, x1 + 160)))
                pt1, pt2 = (x1, y), (x2, y + int(rng.integers(-6, 7)))
            thickness = int(rng.integers(1, 5))
            delta = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.45))
            mask = np.zeros((h, w), dtype=np.float32)
            cv2.line(mask, pt1, pt2, 1.0, thickness=thickness)
            mask = cv2.GaussianBlur(mask, (5, 5), 0.9)
            if corrupted.ndim == 3:
                corrupted = np.clip(corrupted + delta * mask[..., None], 0.0, 1.0)
            else:
                corrupted = np.clip(corrupted + delta * mask, 0.0, 1.0)

    elif mode == 1:
        # Stain / fuzzyball / knot elliptical blob
        cx = int(rng.integers(24, w - 24))
        cy = int(rng.integers(24, h - 24))
        ax1 = int(rng.integers(8, 30))
        ax2 = int(rng.integers(6, 26))
        angle = float(rng.uniform(0, 180))
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(mask, (cx, cy), (ax1, ax2), angle, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (11, 11), 3.0)
        delta = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.45))
        if corrupted.ndim == 3:
            corrupted = np.clip(corrupted + delta * mask[..., None], 0.0, 1.0)
        else:
            corrupted = np.clip(corrupted + delta * mask, 0.0, 1.0)

    elif mode == 2:
        # Local texture disruption / hole / cutout filled with mismatched mean + noise
        bw = int(rng.integers(14, 42))
        bh = int(rng.integers(14, 42))
        x0 = int(rng.integers(16, max(17, w - bw - 16)))
        y0 = int(rng.integers(16, max(17, h - bh - 16)))
        fill_val = float(rng.choice([rng.uniform(0.05, 0.25), rng.uniform(0.75, 0.95)]))
        noise = rng.normal(0.0, 0.05, size=corrupted[y0 : y0 + bh, x0 : x0 + bw].shape).astype(np.float32)
        corrupted[y0 : y0 + bh, x0 : x0 + bw] = np.clip(fill_val + noise, 0.0, 1.0)

    else:
        # Local weave blur / nep / crease smudge (disrupts local yarn structure even at similar mean brightness)
        bw = int(rng.integers(18, 48))
        bh = int(rng.integers(18, 48))
        x0 = int(rng.integers(16, max(17, w - bw - 16)))
        y0 = int(rng.integers(16, max(17, h - bh - 16)))
        patch_roi = corrupted[y0 : y0 + bh, x0 : x0 + bw]
        blurred = cv2.GaussianBlur(patch_roi, (15, 15), 5.0)
        shift = float(rng.uniform(-0.14, 0.14))
        corrupted[y0 : y0 + bh, x0 : x0 + bw] = np.clip(blurred + shift, 0.0, 1.0)

    return corrupted


class FabricPatchDataset(Dataset):
    """In-memory patch dataset for fast GPU training with light textile augmentations."""

    def __init__(
        self,
        patches: Sequence[np.ndarray],
        in_channels: int = 3,
        is_train: bool = True,
        aug_cfg: Optional[Dict] = None,
        seed: int = 42,
    ) -> None:
        self.patches = list(patches)
        self.in_channels = in_channels
        self.is_train = is_train
        self.aug_cfg = aug_cfg or {}
        self.seed = seed
        self._rng: Optional[np.random.Generator] = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            worker_info = torch.utils.data.get_worker_info()
            w_seed = self.seed if worker_info is None else (self.seed + worker_info.id * 1009)
            self._rng = np.random.default_rng(w_seed)
        return self._rng

    def __len__(self) -> int:
        return len(self.patches)

    def _to_tensor(self, arr_f32: np.ndarray) -> torch.Tensor:
        if arr_f32.ndim == 2:
            arr_f32 = arr_f32[..., None]
        return torch.from_numpy(np.ascontiguousarray(arr_f32.transpose(2, 0, 1)))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        patch = self.patches[idx]
        if self.in_channels == 3 and patch.ndim == 2:
            patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2RGB)
        elif self.in_channels == 1 and patch.ndim == 3:
            patch = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)

        target = patch.astype(np.float32) * (1.0 / 255.0)

        if self.is_train:
            rng = self._get_rng()
            if self.aug_cfg.get("horizontal_flip", True) and rng.random() < 0.5:
                target = target[:, ::-1]
            if self.aug_cfg.get("vertical_flip", True) and rng.random() < 0.5:
                target = target[::-1, :]
            if self.aug_cfg.get("random_rotate_90", True):
                k = int(rng.integers(0, 4))
                if k > 0:
                    target = np.rot90(target, k=k, axes=(0, 1))

            target = np.ascontiguousarray(target)

            # Light brightness & contrast jitter (applied to both input and target)
            b_jit = float(self.aug_cfg.get("brightness_jitter", 0.08))
            c_jit = float(self.aug_cfg.get("contrast_jitter", 0.08))
            if b_jit > 0 or c_jit > 0:
                alpha = np.float32(1.0 + rng.uniform(-c_jit, c_jit))
                beta = np.float32(rng.uniform(-b_jit, b_jit))
                mean_val = np.float32(target.mean())
                target = np.clip((target - mean_val) * alpha + mean_val + beta, 0.0, 1.0)

            # Denoising / pseudo-defect input corruption (applied ONLY to inp)
            inp = target.copy()
            defect_prob = float(self.aug_cfg.get("synthetic_defect_prob", 0.65))
            if rng.random() < defect_prob:
                inp = inject_pseudo_defect(inp, rng)

            noise_std = float(self.aug_cfg.get("gaussian_noise_std", 0.02))
            if noise_std > 0:
                inp = np.clip(inp + rng.standard_normal(inp.shape, dtype=np.float32) * np.float32(noise_std), 0.0, 1.0)
        else:
            inp = target

        return self._to_tensor(inp), self._to_tensor(target)


def extract_aitex_splits(
    data_dir: Path,
    patch_size: int = 256,
    stride: int = 192,
    min_std: float = 3.0,
    in_channels: int = 3,
    val_split: float = 0.15,
    seed: int = 42,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[Dict]]:
    """
    Load AITEX Fabric Image Database with strict strip-level train/val separation.

    Returns:
        train_patches: list of defect-free 256x256 RGB/gray patches
        val_patches:   list of held-out defect-free 256x256 patches (from distinct strips)
        defect_items:  list of dicts {'name', 'image', 'mask', 'fabric_id', 'defect_code'}
    """
    nodefect_root = data_dir / "NODefect_images"
    defect_root = data_dir / "Defect_images"
    mask_root = data_dir / "Mask_images"

    if not nodefect_root.exists():
        # Search one level deeper in case dataset was extracted inside a nested directory
        candidates = list(data_dir.rglob("NODefect_images"))
        if candidates:
            base = candidates[0].parent
            nodefect_root = base / "NODefect_images"
            defect_root = base / "Defect_images"
            mask_root = base / "Mask_images"
        else:
            raise FileNotFoundError(f"Could not locate `NODefect_images` under {data_dir}")

    normal_paths = sorted(nodefect_root.rglob("*.png"))
    if not normal_paths:
        raise RuntimeError(f"No PNG files found under {nodefect_root}")

    # Group by fabric texture folder so every fabric type appears in both train and val
    by_fabric: Dict[str, List[Path]] = {}
    for p in normal_paths:
        key = p.parent.name
        by_fabric.setdefault(key, []).append(p)

    rng = random.Random(seed)
    train_paths: List[Path] = []
    val_paths: List[Path] = []
    for key, paths in sorted(by_fabric.items()):
        shuffled = list(paths)
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * val_split))) if len(shuffled) > 1 else 0
        val_paths.extend(shuffled[:n_val])
        train_paths.extend(shuffled[n_val:])

    train_patches: List[np.ndarray] = []
    for p in train_paths:
        img = _load_image(p, in_channels=in_channels)
        train_patches.extend(_slice_patches(img, patch_size=patch_size, stride=stride, min_std=min_std))

    val_patches: List[np.ndarray] = []
    for p in val_paths:
        img = _load_image(p, in_channels=in_channels)
        val_patches.extend(_slice_patches(img, patch_size=patch_size, stride=patch_size, min_std=min_std))

    defect_items: List[Dict] = []
    if defect_root.exists():
        for p in sorted(defect_root.glob("*.png")):
            mask_path = mask_root / f"{p.stem}_mask.png"
            if not mask_path.exists():
                continue
            img = _load_image(p, in_channels=in_channels)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.max() == 0:
                continue

            h, w = img.shape[:2]
            ys, xs = np.where(mask > 0)
            cx = int(np.median(xs))
            cy = int(np.median(ys))
            x0 = max(0, min(w - patch_size, cx - patch_size // 2))
            y0 = max(0, min(h - patch_size, cy - patch_size // 2))

            patch = img[y0 : y0 + patch_size, x0 : x0 + patch_size]
            mask_patch = (mask[y0 : y0 + patch_size, x0 : x0 + patch_size] > 0).astype(np.uint8) * 255
            if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
                patch = cv2.resize(patch, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
                mask_patch = cv2.resize(mask_patch, (patch_size, patch_size), interpolation=cv2.INTER_NEAREST)

            parts = p.stem.split("_")
            defect_code = parts[1] if len(parts) >= 3 else "unk"
            fabric_id = parts[2] if len(parts) >= 3 else "unk"
            defect_items.append(
                {
                    "name": p.stem,
                    "image": patch,
                    "mask": mask_patch,
                    "defect_code": defect_code,
                    "fabric_id": fabric_id,
                }
            )

    return train_patches, val_patches, defect_items


def extract_mvtec_splits(
    data_dir: Path,
    category: str = "carpet",
    patch_size: int = 256,
    in_channels: int = 3,
    val_split: float = 0.15,
    seed: int = 42,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[Dict]]:
    """Load MVTec AD texture category (e.g., carpet or grid) resized to patch_size."""
    cat_dir = data_dir / category
    train_good = sorted((cat_dir / "train" / "good").glob("*.png"))
    if not train_good:
        raise FileNotFoundError(f"No MVTec training images found under {cat_dir / 'train' / 'good'}")

    rng = random.Random(seed)
    rng.shuffle(train_good)
    n_val = max(1, int(round(len(train_good) * val_split)))
    val_files = train_good[:n_val]
    train_files = train_good[n_val:]

    def _load_resized(p: Path) -> np.ndarray:
        img = _load_image(p, in_channels=in_channels)
        return cv2.resize(img, (patch_size, patch_size), interpolation=cv2.INTER_AREA)

    train_patches = [_load_resized(p) for p in train_files]
    val_patches = [_load_resized(p) for p in val_files]

    defect_items: List[Dict] = []
    test_dir = cat_dir / "test"
    gt_dir = cat_dir / "ground_truth"
    if test_dir.exists():
        for sub in sorted(test_dir.iterdir()):
            if not sub.is_dir() or sub.name == "good":
                continue
            for p in sorted(sub.glob("*.png")):
                img = _load_resized(p)
                mask_p = gt_dir / sub.name / f"{p.stem}_mask.png"
                if mask_p.exists():
                    mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
                    mask = cv2.resize(mask, (patch_size, patch_size), interpolation=cv2.INTER_NEAREST)
                    mask = (mask > 0).astype(np.uint8) * 255
                else:
                    mask = np.zeros((patch_size, patch_size), dtype=np.uint8)
                defect_items.append(
                    {
                        "name": f"{category}_{sub.name}_{p.stem}",
                        "image": img,
                        "mask": mask,
                        "defect_code": sub.name,
                        "fabric_id": category,
                    }
                )

    return train_patches, val_patches, defect_items


def generate_synthetic_fabric_splits(
    num_train: int = 64,
    num_val: int = 16,
    num_defect: int = 6,
    patch_size: int = 256,
    in_channels: int = 3,
    seed: int = 42,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[Dict]]:
    """
    Generate realistic plain-weave fabric patches for rapid local CPU/GPU smoke-testing
    without requiring external datasets.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:patch_size, :patch_size].astype(np.float32)

    def _make_clean_patch() -> np.ndarray:
        fx = float(rng.uniform(0.11, 0.16))
        fy = float(rng.uniform(0.10, 0.15))
        px = float(rng.uniform(0, 2 * np.pi))
        py = float(rng.uniform(0, 2 * np.pi))
        weave = (
            0.50
            + 0.22 * np.cos(2.0 * np.pi * fx * xx + px)
            + 0.20 * np.cos(2.0 * np.pi * fy * yy + py)
            + 0.08 * np.cos(2.0 * np.pi * fx * xx + px) * np.cos(2.0 * np.pi * fy * yy + py)
        )
        base_lvl = float(rng.uniform(115.0, 155.0))
        img = base_lvl + 65.0 * (weave - 0.5)
        img += rng.normal(0.0, 4.0, size=(patch_size, patch_size)).astype(np.float32)
        u8 = np.clip(img, 0, 255).astype(np.uint8)
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB) if in_channels == 3 else u8

    train_patches = [_make_clean_patch() for _ in range(num_train)]
    val_patches = [_make_clean_patch() for _ in range(num_val)]

    defect_items: List[Dict] = []
    for i in range(num_defect):
        clean = _make_clean_patch().astype(np.float32) / 255.0
        defect_f32 = inject_pseudo_defect(clean, rng)
        diff = np.abs(defect_f32 - clean).mean(axis=-1) if defect_f32.ndim == 3 else np.abs(defect_f32 - clean)
        mask = (diff > 0.05).astype(np.uint8) * 255
        defect_u8 = np.clip(defect_f32 * 255.0, 0, 255).astype(np.uint8)
        defect_items.append(
            {
                "name": f"synthetic_defect_{i + 1:02d}",
                "image": defect_u8,
                "mask": mask,
                "defect_code": "synthetic",
                "fabric_id": "weave_sim",
            }
        )
    return train_patches, val_patches, defect_items


def build_dataloaders(
    train_patches: Sequence[np.ndarray],
    val_patches: Sequence[np.ndarray],
    cfg: Dict,
) -> Tuple[DataLoader, DataLoader]:
    """Create PyTorch train & validation DataLoaders."""
    in_channels = int(cfg["data"].get("in_channels", 3))
    batch_size = int(cfg["training"].get("batch_size", 32))
    num_workers = int(cfg["data"].get("num_workers", 2))
    seed = int(cfg["project"].get("seed", 42))
    aug_cfg = cfg.get("augmentation", {})

    train_ds = FabricPatchDataset(
        train_patches, in_channels=in_channels, is_train=True, aug_cfg=aug_cfg, seed=seed
    )
    val_ds = FabricPatchDataset(
        val_patches, in_channels=in_channels, is_train=False, aug_cfg=None, seed=seed
    )

    pin_mem = torch.cuda.is_available()
    if num_workers > 0:
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)
    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, max(1, len(train_ds))),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=len(train_ds) >= batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, max(1, len(val_ds))),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    return train_loader, val_loader
