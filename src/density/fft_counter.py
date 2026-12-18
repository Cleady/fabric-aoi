"""
Module 1: Fabric Thread Density Counter via 2D Fast Fourier Transform (2D FFT).

Measures warp (vertical yarn, sợi dọc) and weft (horizontal yarn, sợi ngang)
thread density expressed in threads per 5 cm (sợi / 5cm) using:
  1. Illumination detrending + 2D Hann windowing (eliminates border cross-leakage).
  2. 2D FFT Magnitude Spectrum with physical bandpass filtering.
  3. Directional cone search (allowing slight fabric tilt) + 2D peak detection
     with sub-pixel parabolic refinement & harmonic check.
  4. Annotated visualization export (Original + 2D FFT Spectrum + 1D Frequency Profiles).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from scipy.ndimage import gaussian_filter, maximum_filter


@dataclass
class DensityResult:
    """Structured output of 2D FFT fabric thread density analysis."""

    warp_threads_per_5cm: float
    weft_threads_per_5cm: float
    warp_freq_cyc_per_px: float
    weft_freq_cyc_per_px: float
    warp_peak_uv: Tuple[float, float]   # (u, v) in shifted spectrum pixel coordinates
    weft_peak_uv: Tuple[float, float]   # (u, v) in shifted spectrum pixel coordinates
    warp_angle_deg: float
    weft_angle_deg: float
    cm_per_pixel: float
    image_shape: Tuple[int, int]        # (H, W)
    warp_confidence: float
    weft_confidence: float


class FFTThreadDensityCounter:
    """Counts warp & weft thread density (threads/5cm) from woven fabric images."""

    def __init__(
        self,
        min_threads_per_5cm: float = 15.0,
        max_threads_per_5cm: float = 450.0,
        angle_tolerance_deg: float = 25.0,
        detrend_sigma: float = 15.0,
    ) -> None:
        self.min_threads_per_5cm = float(min_threads_per_5cm)
        self.max_threads_per_5cm = float(max_threads_per_5cm)
        self.angle_tolerance_deg = float(angle_tolerance_deg)
        self.detrend_sigma = float(detrend_sigma)

    @staticmethod
    def resolve_cm_per_pixel(
        image_width_px: int,
        cm_per_pixel: Optional[float] = None,
        fov_width_cm: Optional[float] = None,
    ) -> float:
        if cm_per_pixel is not None and cm_per_pixel > 0:
            return float(cm_per_pixel)
        if fov_width_cm is not None and fov_width_cm > 0:
            return float(fov_width_cm) / float(image_width_px)
        raise ValueError("Must provide either positive `cm_per_pixel` or `fov_width_cm`.")

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """Convert to grayscale, remove slow illumination gradient, and apply 2D Hann window."""
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            gray = image.astype(np.float32)

        # High-pass illumination detrending so uneven lighting doesn't swamp low frequencies
        bg = gaussian_filter(gray, sigma=self.detrend_sigma)
        detrended = gray - bg
        std = float(np.std(detrended))
        if std > 1e-6:
            detrended = (detrended - float(np.mean(detrended))) / std

        h, w = detrended.shape
        hann_y = np.hanning(h).astype(np.float32)
        hann_x = np.hanning(w).astype(np.float32)
        window_2d = np.outer(hann_y, hann_x)
        return detrended * window_2d

    @staticmethod
    def _subpixel_refine(spectrum: np.ndarray, row: int, col: int) -> Tuple[float, float]:
        """Parabolic 1D sub-pixel peak refinement along row and column."""
        h, w = spectrum.shape
        dr = 0.0
        dc = 0.0
        if 0 < row < h - 1:
            y0, y1, y2 = spectrum[row - 1, col], spectrum[row, col], spectrum[row + 1, col]
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-9:
                dr = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
        if 0 < col < w - 1:
            x0, x1, x2 = spectrum[row, col - 1], spectrum[row, col], spectrum[row, col + 1]
            denom = x0 - 2.0 * x1 + x2
            if abs(denom) > 1e-9:
                dc = float(np.clip(0.5 * (x0 - x2) / denom, -0.5, 0.5))
        return float(row) + dr, float(col) + dc

    def _detect_directional_peak(
        self,
        mag_norm: np.ndarray,
        fx_grid: np.ndarray,
        fy_grid: np.ndarray,
        f_rad: np.ndarray,
        f_min: float,
        f_max: float,
        axis: str,
    ) -> Tuple[float, float, float, float, float]:
        """
        Locate fundamental frequency peak in either 'warp' (near horizontal fx-axis)
        or 'weft' (near vertical fy-axis) cone inside the bandpass ring [f_min, f_max].

        Returns:
            (peak_row, peak_col, freq_cyc_per_px, angle_deg, confidence_snr)
        """
        h, w = mag_norm.shape
        cy, cx = h // 2, w // 2
        tol_rad = np.deg2rad(self.angle_tolerance_deg)

        # Bandpass mask in cycles/pixel
        band_mask = (f_rad >= f_min) & (f_rad <= f_max)
        # Keep away from the exact DC center by at least 4 bins
        yy, xx = np.ogrid[:h, :w]
        dc_guard = ((yy - cy) ** 2 + (xx - cx) ** 2) >= 16

        if axis == "warp":
            # Vertical threads repeat horizontally -> peaks lie near +fx axis (fx > 0, |atan2(fy, fx)| <= tol)
            angles = np.abs(np.arctan2(fy_grid, fx_grid))
            cone_mask = (fx_grid > 0) & (angles <= tol_rad)
        else:
            # Horizontal threads repeat vertically -> peaks lie near +fy axis (fy > 0, |atan2(fx, fy)| <= tol)
            angles = np.abs(np.arctan2(fx_grid, fy_grid))
            cone_mask = (fy_grid > 0) & (angles <= tol_rad)

        valid_mask = band_mask & dc_guard & cone_mask
        if not np.any(valid_mask):
            # Fallback to wider half-plane inside bandpass if user passed tight tolerances
            valid_mask = band_mask & dc_guard & ((fx_grid > 0) if axis == "warp" else (fy_grid > 0))

        # Suppress narrow noise spikes with slight smoothing before peak detection
        smooth_spec = gaussian_filter(mag_norm, sigma=1.0)
        local_max = (smooth_spec == maximum_filter(smooth_spec, size=5)) & valid_mask

        masked_vals = np.where(local_max, smooth_spec, -1.0)
        if masked_vals.max() <= 0:
            masked_vals = np.where(valid_mask, smooth_spec, -1.0)

        flat_idx = int(np.argmax(masked_vals))
        peak_r, peak_c = divmod(flat_idx, w)
        peak_val = float(smooth_spec[peak_r, peak_c])

        # Harmonic check: if half-frequency bin inside valid_mask also has strong energy (>= 55% of peak),
        # prefer the fundamental frequency rather than its 2nd harmonic.
        half_r = int(round(cy + 0.5 * (peak_r - cy)))
        half_c = int(round(cx + 0.5 * (peak_c - cx)))
        if 2 <= half_r < h - 2 and 2 <= half_c < w - 2 and valid_mask[half_r, half_c]:
            patch = smooth_spec[half_r - 2 : half_r + 3, half_c - 2 : half_c + 3]
            local_best = float(patch.max())
            bg_median = float(np.median(smooth_spec[valid_mask]))
            if (local_best - bg_median) >= 0.55 * max(peak_val - bg_median, 1e-6):
                pr_off, pc_off = divmod(int(np.argmax(patch)), 5)
                peak_r = half_r - 2 + pr_off
                peak_c = half_c - 2 + pc_off
                peak_val = local_best

        ref_r, ref_c = self._subpixel_refine(smooth_spec, peak_r, peak_c)
        fx = (ref_c - cx) / float(w)
        fy = (ref_r - cy) / float(h)
        freq = float(np.hypot(fx, fy))
        angle_deg = float(np.rad2deg(np.arctan2(fy, fx)))

        region_vals = smooth_spec[valid_mask]
        med = float(np.median(region_vals))
        mad = float(np.median(np.abs(region_vals - med))) + 1e-6
        confidence_snr = max(0.0, (peak_val - med) / (1.4826 * mad))

        return ref_r, ref_c, freq, angle_deg, confidence_snr

    def measure(
        self,
        image: np.ndarray,
        cm_per_pixel: Optional[float] = None,
        fov_width_cm: Optional[float] = None,
        save_vis_path: Optional[str | Path] = None,
    ) -> DensityResult:
        """
        Measure warp and weft thread densities (threads/5cm) and optionally export visualization.
        """
        h, w = image.shape[:2]
        cm_px = self.resolve_cm_per_pixel(w, cm_per_pixel=cm_per_pixel, fov_width_cm=fov_width_cm)

        windowed = self._preprocess(image)
        fft_shift = np.fft.fftshift(np.fft.fft2(windowed))
        mag = np.abs(fft_shift)
        mag_log = np.log1p(mag)

        # Normalize log magnitude for stable peak detection
        mag_norm = (mag_log - mag_log.min()) / (mag_log.max() - mag_log.min() + 1e-8)

        # Frequency grids in cycles/pixel
        cy, cx = h // 2, w // 2
        u = (np.arange(w) - cx) / float(w)
        v = (np.arange(h) - cy) / float(h)
        fx_grid, fy_grid = np.meshgrid(u, v)
        f_rad = np.hypot(fx_grid, fy_grid)

        # Convert physical thread density bounds (threads/5cm) into cycles/pixel
        # threads_per_5cm = freq_cyc_per_px * (5.0 / cm_px)
        f_min = max(4.0 / float(min(h, w)), self.min_threads_per_5cm * cm_px / 5.0)
        f_max = min(0.46, self.max_threads_per_5cm * cm_px / 5.0)
        if f_min >= f_max:
            f_min = 4.0 / float(min(h, w))
            f_max = 0.45

        wr, wc, w_freq, w_ang, w_snr = self._detect_directional_peak(
            mag_norm, fx_grid, fy_grid, f_rad, f_min, f_max, axis="warp"
        )
        tr, tc, t_freq, t_ang, t_snr = self._detect_directional_peak(
            mag_norm, fx_grid, fy_grid, f_rad, f_min, f_max, axis="weft"
        )

        scale_5cm = 5.0 / cm_px
        result = DensityResult(
            warp_threads_per_5cm=round(w_freq * scale_5cm, 2),
            weft_threads_per_5cm=round(t_freq * scale_5cm, 2),
            warp_freq_cyc_per_px=round(w_freq, 5),
            weft_freq_cyc_per_px=round(t_freq, 5),
            warp_peak_uv=(round(wc, 2), round(wr, 2)),
            weft_peak_uv=(round(tc, 2), round(tr, 2)),
            warp_angle_deg=round(w_ang, 2),
            weft_angle_deg=round(t_ang, 2),
            cm_per_pixel=cm_px,
            image_shape=(h, w),
            warp_confidence=round(w_snr, 2),
            weft_confidence=round(t_snr, 2),
        )

        if save_vis_path is not None:
            self._save_visualization(
                image=image,
                mag_log=mag_log,
                f_min=f_min,
                f_max=f_max,
                result=result,
                save_path=Path(save_vis_path),
            )

        return result

    def _save_visualization(
        self,
        image: np.ndarray,
        mag_log: np.ndarray,
        f_min: float,
        f_max: float,
        result: DensityResult,
        save_path: Path,
    ) -> None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        h, w = image.shape[:2]
        cy, cx = h // 2, w // 2
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=140)
        fig.patch.set_facecolor("#0f172a")

        # Panel 1: Original fabric with density annotation & pitch guide lines
        ax0 = axes[0]
        ax0.imshow(rgb)
        ax0.set_title("Original Fabric & Measured Density", color="white", fontsize=12, fontweight="bold", pad=10)
        ax0.axis("off")

        # Draw subtle pitch lines in top-left corner to show measured yarn spacing
        if result.warp_freq_cyc_per_px > 1e-4:
            warp_pitch_px = 1.0 / result.warp_freq_cyc_per_px
            for k in range(1, 7):
                x_pos = 16 + k * warp_pitch_px
                if x_pos < w * 0.45:
                    ax0.plot([x_pos, x_pos], [14, min(h * 0.32, 90)], color="#38bdf8", lw=1.2, alpha=0.85)
        if result.weft_freq_cyc_per_px > 1e-4:
            weft_pitch_px = 1.0 / result.weft_freq_cyc_per_px
            for k in range(1, 7):
                y_pos = 14 + k * weft_pitch_px
                if y_pos < h * 0.35:
                    ax0.plot([16, min(w * 0.38, 100)], [y_pos, y_pos], color="#fb923c", lw=1.2, alpha=0.85)

        info_text = (
            f"Warp (Sợi dọc): {result.warp_threads_per_5cm:.1f} threads / 5cm\n"
            f"Weft (Sợi ngang): {result.weft_threads_per_5cm:.1f} threads / 5cm\n"
            f"FOV Width: {w * result.cm_per_pixel:.2f} cm  ({result.cm_per_pixel * 10:.4f} mm/px)"
        )
        ax0.text(
            0.03,
            0.04,
            info_text,
            transform=ax0.transAxes,
            color="white",
            fontsize=9.5,
            fontweight="bold",
            verticalalignment="bottom",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#0f172a", edgecolor="#38bdf8", alpha=0.88),
        )

        # Panel 2: 2D FFT Log Magnitude Spectrum with bandpass rings & symmetric peaks
        ax1 = axes[1]
        ax1.imshow(mag_log, cmap="magma")
        ax1.set_title("2D FFT Magnitude Spectrum + Bandpass Peaks", color="white", fontsize=12, fontweight="bold", pad=10)
        ax1.axis("off")

        r_min_px = f_min * min(h, w)
        r_max_px = f_max * min(h, w)
        ax1.add_patch(Circle((cx, cy), r_min_px, fill=False, edgecolor="#94a3b8", ls="--", lw=1.0, alpha=0.75))
        ax1.add_patch(Circle((cx, cy), r_max_px, fill=False, edgecolor="#94a3b8", ls="--", lw=1.0, alpha=0.75))

        wc, wr = result.warp_peak_uv
        tc, tr = result.weft_peak_uv
        # Plot conjugate-symmetric pairs
        for (px, py, color, label) in [
            (wc, wr, "#38bdf8", "Warp Peak"),
            (2 * cx - wc, 2 * cy - wr, "#38bdf8", None),
            (tc, tr, "#fb923c", "Weft Peak"),
            (2 * cx - tc, 2 * cy - tr, "#fb923c", None),
        ]:
            ax1.scatter([px], [py], s=110, facecolors="none", edgecolors=color, linewidths=2.0, label=label)
        ax1.legend(loc="upper right", facecolor="#1e293b", edgecolor="#475569", labelcolor="white", fontsize=8.5)

        # Panel 3: Directional 1D Spectrum Profiles in threads/5cm
        ax2 = axes[2]
        ax2.set_facecolor("#1e293b")
        scale_5cm = 5.0 / result.cm_per_pixel

        # Extract angularly averaged strip along horizontal (warp) & vertical (weft) bands
        band_half_h = max(3, int(round(h * 0.04)))
        band_half_w = max(3, int(round(w * 0.04)))
        warp_profile = mag_log[cy - band_half_h : cy + band_half_h + 1, cx:].mean(axis=0)
        weft_profile = mag_log[cy:, cx - band_half_w : cx + band_half_w + 1].mean(axis=1)

        warp_axis_5cm = (np.arange(len(warp_profile)) / float(w)) * scale_5cm
        weft_axis_5cm = (np.arange(len(weft_profile)) / float(h)) * scale_5cm

        ax2.plot(warp_axis_5cm, warp_profile, color="#38bdf8", lw=1.8, label="Warp Spectrum (Horizontal)")
        ax2.plot(weft_axis_5cm, weft_profile, color="#fb923c", lw=1.8, label="Weft Spectrum (Vertical)")
        ax2.axvline(result.warp_threads_per_5cm, color="#38bdf8", ls="--", lw=1.4, alpha=0.9)
        ax2.axvline(result.weft_threads_per_5cm, color="#fb923c", ls="--", lw=1.4, alpha=0.9)
        ax2.axvspan(self.min_threads_per_5cm, self.max_threads_per_5cm, color="#334155", alpha=0.28, label="Bandpass Window")

        max_x = min(self.max_threads_per_5cm * 1.15, max(warp_axis_5cm[-1], weft_axis_5cm[-1]))
        ax2.set_xlim(0, max_x)
        ax2.set_title("1D Bandpass Frequency Profile", color="white", fontsize=12, fontweight="bold", pad=10)
        ax2.set_xlabel("Thread Density (threads / 5 cm)", color="#cbd5e1", fontsize=10)
        ax2.set_ylabel("Log FFT Magnitude", color="#cbd5e1", fontsize=10)
        ax2.tick_params(colors="#cbd5e1")
        for spine in ax2.spines.values():
            spine.set_color("#475569")
        ax2.grid(color="#334155", alpha=0.5, ls=":")
        ax2.legend(loc="upper right", facecolor="#0f172a", edgecolor="#475569", labelcolor="white", fontsize=8.5)

        plt.tight_layout()
        fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)


def generate_synthetic_woven_fabric(
    size: int = 512,
    fov_width_cm: float = 2.5,
    warp_threads_per_5cm: float = 140.0,
    weft_threads_per_5cm: float = 110.0,
    tilt_deg: float = 1.5,
    noise_std: float = 6.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Synthesize a physically calibrated plain-weave textile image with known ground-truth
    warp/weft density (useful for validating 2D FFT accuracy).
    """
    rng = np.random.default_rng(seed)
    cm_px = fov_width_cm / float(size)
    f_warp = warp_threads_per_5cm * cm_px / 5.0  # cycles/pixel
    f_weft = weft_threads_per_5cm * cm_px / 5.0

    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    theta = np.deg2rad(tilt_deg)
    xr = xx * np.cos(theta) + yy * np.sin(theta)
    yr = -xx * np.sin(theta) + yy * np.cos(theta)

    # Plain-weave interlacing texture: warp/weft yarns + subtle cross-modulation + lighting vignette
    warp_wave = 0.5 + 0.5 * np.cos(2.0 * np.pi * f_warp * xr)
    weft_wave = 0.5 + 0.5 * np.cos(2.0 * np.pi * f_weft * yr)
    interlace = 0.55 * warp_wave + 0.45 * weft_wave + 0.18 * np.cos(2.0 * np.pi * f_warp * xr) * np.cos(2.0 * np.pi * f_weft * yr)

    # Gentle uneven illumination gradient to verify detrending robustness
    illum = 1.0 - 0.14 * (((xx - size * 0.45) / size) ** 2 + ((yy - size * 0.5) / size) ** 2)
    img = (115.0 + 85.0 * interlace) * illum
    img += rng.normal(0.0, noise_std, size=(size, size)).astype(np.float32)
    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure fabric thread density (threads/5cm) via 2D FFT.")
    parser.add_argument("--image", type=str, default=None, help="Path to fabric image. If omitted, uses synthetic sample.")
    parser.add_argument("--fov-width-cm", type=float, default=2.5, help="Physical width of image FOV in cm.")
    parser.add_argument("--cm-per-pixel", type=float, default=None, help="Direct scale in cm/pixel (overrides --fov-width-cm).")
    parser.add_argument("--min-density", type=float, default=15.0, help="Bandpass lower bound (threads/5cm).")
    parser.add_argument("--max-density", type=float, default=450.0, help="Bandpass upper bound (threads/5cm).")
    parser.add_argument("--output", type=str, default="outputs/results/density_test.png", help="Output visualization path.")
    parser.add_argument("--save-synthetic", type=str, default=None, help="Optional path to save synthetic fabric test image.")
    args = parser.parse_args()

    if args.image is not None:
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(f"Could not read image at: {args.image}")
    else:
        img = generate_synthetic_woven_fabric(
            size=512,
            fov_width_cm=args.fov_width_cm,
            warp_threads_per_5cm=140.0,
            weft_threads_per_5cm=110.0,
        )
        if args.save_synthetic:
            Path(args.save_synthetic).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(args.save_synthetic, img)

    counter = FFTThreadDensityCounter(
        min_threads_per_5cm=args.min_density,
        max_threads_per_5cm=args.max_density,
    )
    res = counter.measure(
        img,
        cm_per_pixel=args.cm_per_pixel,
        fov_width_cm=args.fov_width_cm,
        save_vis_path=args.output,
    )
    print("=== 2D FFT Fabric Thread Density Result ===")
    print(f"  Image Shape         : {res.image_shape[1]}x{res.image_shape[0]} px")
    print(f"  Scale               : {res.cm_per_pixel:.6f} cm/px")
    print(f"  Warp (Sợi dọc)      : {res.warp_threads_per_5cm:.2f} threads/5cm (SNR={res.warp_confidence:.1f})")
    print(f"  Weft (Sợi ngang)    : {res.weft_threads_per_5cm:.2f} threads/5cm (SNR={res.weft_confidence:.1f})")
    print(f"  Visualization saved : {args.output}")


if __name__ == "__main__":
    main()
