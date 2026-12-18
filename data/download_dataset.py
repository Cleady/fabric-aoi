"""
Download public textile/fabric inspection datasets from Kaggle.

Supported presets:
  - aitex: AITEX Fabric Image Database (nexuswho/aitex-fabric-image-database, ~176 MB)
  - mvtec: MVTec Anomaly Detection (ipythonx/mvtec-ad, ~5.2 GB; carpet/grid subsets)

Usage:
  python data/download_dataset.py --dataset aitex --output-dir data/raw/aitex
  python data/download_dataset.py --dataset mvtec --output-dir data/raw/mvtec
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DATASET_SLUGS = {
    "aitex": "nexuswho/aitex-fabric-image-database",
    "mvtec": "ipythonx/mvtec-ad",
}


def check_kaggle_credentials() -> Path:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        raise FileNotFoundError(
            f"Kaggle API token not found at {kaggle_json}.\n"
            "Go to Kaggle -> Settings -> API -> Create New Token and save kaggle.json there."
        )
    return kaggle_json


def download_kaggle_dataset(dataset_key: str, output_dir: Path, force: bool = False) -> Path:
    if dataset_key not in DATASET_SLUGS:
        raise ValueError(f"Unsupported dataset '{dataset_key}'. Choose from: {list(DATASET_SLUGS.keys())}")

    check_kaggle_credentials()
    slug = DATASET_SLUGS[dataset_key]
    output_dir.mkdir(parents=True, exist_ok=True)

    if any(output_dir.iterdir()) and not force:
        print(f"[INFO] Output directory already populated: {output_dir} (use --force to re-download)")
        return output_dir

    kaggle_exe = shutil.which("kaggle")
    if not kaggle_exe:
        raise RuntimeError("Kaggle CLI ('kaggle') not found in PATH. Install via `pip install kaggle`.")

    cmd = [
        kaggle_exe,
        "datasets",
        "download",
        "-d",
        slug,
        "-p",
        str(output_dir),
        "--unzip",
    ]
    print(f"[INFO] Downloading {slug} -> {output_dir} ...")
    subprocess.run(cmd, check=True)
    print(f"[OK] Dataset downloaded and extracted to: {output_dir}")
    return output_dir


def export_quick_samples(raw_dir: Path, samples_dir: Path, max_normal: int = 3, max_defect: int = 3) -> None:
    """Copy a few small 256x256 cropped sample patches into data/samples/ for quick local testing."""
    import cv2

    samples_dir.mkdir(parents=True, exist_ok=True)
    normal_imgs = sorted((raw_dir / "NODefect_images").rglob("*.png"))
    defect_imgs = sorted((raw_dir / "Defect_images").rglob("*.png"))
    mask_dir = raw_dir / "Mask_images"

    saved = 0
    for idx, img_path in enumerate(normal_imgs[:max_normal]):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        x0 = max(0, (w - 256) // 2)
        patch = img[: min(h, 256), x0 : x0 + 256]
        if patch.shape[0] == 256 and patch.shape[1] == 256:
            out_path = samples_dir / f"sample_normal_{idx + 1:02d}.png"
            cv2.imwrite(str(out_path), patch)
            saved += 1

    defect_saved = 0
    for img_path in defect_imgs:
        if defect_saved >= max_defect:
            break
        mask_path = mask_dir / f"{img_path.stem}_mask.png"
        if not mask_path.exists():
            continue
        img = cv2.imread(str(img_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None or mask.max() == 0:
            continue
        ys, xs = (mask > 0).nonzero()
        cx = int(xs.mean())
        h, w = img.shape[:2]
        x0 = max(0, min(w - 256, cx - 128))
        patch = img[: min(h, 256), x0 : x0 + 256]
        mask_patch = mask[: min(h, 256), x0 : x0 + 256]
        if patch.shape[0] == 256 and patch.shape[1] == 256:
            defect_saved += 1
            cv2.imwrite(str(samples_dir / f"sample_defect_{defect_saved:02d}.png"), patch)
            cv2.imwrite(str(samples_dir / f"sample_defect_{defect_saved:02d}_mask.png"), mask_patch)
            saved += 1

    print(f"[OK] Saved {saved} quick-test sample patches into {samples_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Fabric-AOI dataset from Kaggle.")
    parser.add_argument("--dataset", type=str, default="aitex", choices=list(DATASET_SLUGS.keys()))
    parser.add_argument("--output-dir", type=str, default="data/raw/aitex")
    parser.add_argument("--samples-dir", type=str, default="data/samples")
    parser.add_argument("--export-samples", action="store_true", help="Also extract quick 256x256 sample patches.")
    parser.add_argument("--force", action="store_true", help="Force re-download even if directory is non-empty.")
    args = parser.parse_args()

    out_dir = download_kaggle_dataset(args.dataset, Path(args.output_dir), force=args.force)
    if args.export_samples and args.dataset == "aitex":
        export_quick_samples(out_dir, Path(args.samples_dir))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
