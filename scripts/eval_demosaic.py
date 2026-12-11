"""Honest, three-zone evaluation benchmark for ltx-2-mlx video mosaic removal.

Evaluates demosaic quality across:
  - Spatial zones:
      * M  (Mask interior)        -- true restoration quality (never hidden by whole-frame PSNR)
      * B  (Boundary seam ring)   -- feathering, haloing, color shift
      * U  (Untouched background) -- verifies zero collateral drift
  - Baselines:
      * B0: Mosaiced input (lower bound)
      * B1: Classical Gaussian deblocking inside M (non-AI baseline)
      * B2: ltx-2-mlx demosaic with base model only (no LoRA ablation)
      * Ours: ltx-2-mlx demosaic with demosaic IC-LoRA (e.g. kiyo-ltx-v1)
  - Dimensions:
      * Detector accuracy (IoU, Recall, Precision, Clean-frame FP rate)
      * Restoration quality (Mask-PSNR, Mask-SSIM, Blockiness reduction, Sharpness ratio)
      * Temporal consistency (Flicker ratio, window-seam jump ratio)
      * Engineering fidelity (Background PSNR, audio stream copy, wall time, RTF)

Outputs:
  - report.json        (machine-readable metrics)
  - report.md          (human-readable comparison table)
  - comparison.png     (labeled side-by-side keyframe + zoomed ROI strip)
  - comparison.mp4     (labeled side-by-side video for human blind inspection)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from ltx_pipelines_mlx.demosaic import DemosaicPipeline
from ltx_pipelines_mlx.demosaic_utils import (
    BBox,
    apply_mosaic_to_frames,
    decode_video_frames_rgb,
    detect_mosaic_mask_grid,
    encode_frames_with_audio,
    feather_mask,
    mask_from_bbox,
    parse_bbox,
)


@dataclass
class DetectorMetrics:
    iou: float
    recall: float
    precision: float
    clean_fp_rate: float


@dataclass
class MethodMetrics:
    name: str
    elapsed_s: float
    rtf: float
    audio_preserved: bool
    mask_psnr: float
    mask_ssim: float
    blockiness_score: float
    blockiness_reduction_pct: float
    sharpness_ratio: float
    boundary_mae: float
    bg_psnr: float
    bg_mae: float
    temporal_flicker_ratio: float
    window_seam_ratio: float


def _psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    a_f = a.astype(np.float64)
    b_f = b.astype(np.float64)
    diff2 = (a_f - b_f) ** 2
    if mask is not None:
        m = mask.astype(bool)
        if not np.any(m):
            return float("inf")
        mse = float(diff2[m].mean())
    else:
        mse = float(diff2.mean())
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def _ssim_map(img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
    """Compute per-pixel SSIM map averaged over RGB channels (Gaussian sigma=1.5)."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    x = img1.astype(np.float64)
    y = img2.astype(np.float64)
    ssim_channels = []
    for ch in range(3):
        xc = x[:, :, ch]
        yc = y[:, :, ch]
        mu_x = ndimage.gaussian_filter(xc, sigma=1.5)
        mu_y = ndimage.gaussian_filter(yc, sigma=1.5)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sig_x2 = np.maximum(0.0, ndimage.gaussian_filter(xc * xc, sigma=1.5) - mu_x2)
        sig_y2 = np.maximum(0.0, ndimage.gaussian_filter(yc * yc, sigma=1.5) - mu_y2)
        sig_xy = ndimage.gaussian_filter(xc * yc, sigma=1.5) - mu_xy
        num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
        ssim_channels.append(num / np.maximum(den, 1e-12))
    return np.mean(ssim_channels, axis=0)


def _blockiness_score(frame_rgb: np.ndarray, mask_bool: np.ndarray) -> float:
    """Quantify axis-aligned step-edge blockiness inside ``mask_bool``.

    Higher = stronger pixelation grid artifacts (flat interior + sharp H/V step edges).
    """
    if not np.any(mask_bool):
        return 0.0
    img = frame_rgb.astype(np.float32)
    dx = np.abs(img[:, 1:, :] - img[:, :-1, :]).mean(axis=2)
    dy = np.abs(img[1:, :, :] - img[:-1, :, :]).mean(axis=2)

    mx_mask = mask_bool[:, 1:] & mask_bool[:, :-1]
    my_mask = mask_bool[1:, :] & mask_bool[:-1, :]
    if not np.any(mx_mask) or not np.any(my_mask):
        return 0.0

    # In a block mosaic, most pixel diffs are ~0 (flat) while block borders have sharp jumps,
    # creating a high ratio of P95/mean or fraction of flat pixels coupled with strong step edges.
    dx_v = dx[mx_mask]
    dy_v = dy[my_mask]
    flat_frac = 0.5 * (float((dx_v < 2.0).mean()) + float((dy_v < 2.0).mean()))
    step_energy = 0.5 * (float(np.percentile(dx_v, 95)) + float(np.percentile(dy_v, 95)))
    return float(flat_frac * step_energy)


def _laplacian_var(frame_rgb: np.ndarray, mask_bool: np.ndarray) -> float:
    if not np.any(mask_bool):
        return 0.0
    gray = frame_rgb.astype(np.float32).mean(axis=2)
    lap = ndimage.laplace(gray)
    return float(np.var(lap[mask_bool]))


def evaluate_detector(
    clean_frames: list[np.ndarray],
    mosaiced_frames: list[np.ndarray],
    gt_mask: np.ndarray,
) -> DetectorMetrics:
    gt_bool = gt_mask >= 0.5
    ious, recalls, precisions, fps = [], [], [], []
    for clean_f, mos_f in zip(clean_frames, mosaiced_frames):
        pred = detect_mosaic_mask_grid(mos_f) >= 0.5
        inter = int(np.logical_and(pred, gt_bool).sum())
        union = int(np.logical_or(pred, gt_bool).sum())
        ious.append(inter / max(1, union))
        recalls.append(inter / max(1, int(gt_bool.sum())))
        precisions.append(inter / max(1, int(pred.sum())))

        clean_pred = detect_mosaic_mask_grid(clean_f) >= 0.5
        fps.append(float(clean_pred.mean()))

    return DetectorMetrics(
        iou=float(np.mean(ious)),
        recall=float(np.mean(recalls)),
        precision=float(np.mean(precisions)),
        clean_fp_rate=float(np.mean(fps)),
    )


def build_classical_deblock_baseline(
    mosaiced_frames: list[np.ndarray],
    gt_mask: np.ndarray,
    *,
    blur_sigma: float = 4.0,
) -> list[np.ndarray]:
    """B1: simple Gaussian deblocking inside M with feathered blend."""
    alpha = feather_mask(gt_mask, dilate_px=4, feather_px=8)[..., None]
    out: list[np.ndarray] = []
    for f in mosaiced_frames:
        blurred = np.empty_like(f, dtype=np.float32)
        for ch in range(3):
            blurred[:, :, ch] = ndimage.gaussian_filter(f[:, :, ch].astype(np.float32), sigma=blur_sigma)
        blended = f.astype(np.float32) * (1.0 - alpha) + blurred * alpha
        out.append(np.clip(np.round(blended), 0, 255).astype(np.uint8))
    return out


def compute_method_metrics(
    name: str,
    pred_frames: list[np.ndarray],
    gt_frames: list[np.ndarray],
    gt_mask: np.ndarray,
    *,
    b0_blockiness: float,
    elapsed_s: float,
    fps: float,
    audio_preserved: bool,
    window_stride: int,
) -> MethodMetrics:
    n = min(len(pred_frames), len(gt_frames))
    m_bool = gt_mask >= 0.5
    dilated = ndimage.binary_dilation(m_bool, iterations=12)
    b_bool = dilated & (~m_bool)
    u_bool = ~dilated

    m_psnrs, m_ssims, blocks, sharp_ratios, b_maes, u_psnrs, u_maes = [], [], [], [], [], [], []
    for i in range(n):
        pf, gf = pred_frames[i], gt_frames[i]
        m_psnrs.append(_psnr(pf, gf, m_bool))
        m_ssims.append(float(_ssim_map(pf, gf)[m_bool].mean()))
        blocks.append(_blockiness_score(pf, m_bool))

        gt_lv = _laplacian_var(gf, m_bool)
        pred_lv = _laplacian_var(pf, m_bool)
        sharp_ratios.append(pred_lv / max(1e-6, gt_lv))

        if np.any(b_bool):
            b_maes.append(float(np.abs(pf[b_bool].astype(np.float32) - gf[b_bool].astype(np.float32)).mean()))
        if np.any(u_bool):
            u_psnrs.append(_psnr(pf, gf, u_bool))
            u_maes.append(float(np.abs(pf[u_bool].astype(np.float32) - gf[u_bool].astype(np.float32)).mean()))

    # Temporal consistency inside M
    pred_diffs, gt_diffs = [], []
    seam_diffs, inner_diffs = [], []
    for i in range(1, n):
        pd = float(
            np.abs(pred_frames[i][m_bool].astype(np.float32) - pred_frames[i - 1][m_bool].astype(np.float32)).mean()
        )
        gd = float(np.abs(gt_frames[i][m_bool].astype(np.float32) - gt_frames[i - 1][m_bool].astype(np.float32)).mean())
        pred_diffs.append(pd)
        gt_diffs.append(gd)
        if window_stride > 0 and (i % window_stride == 0 or (i - 1) % window_stride == 0):
            seam_diffs.append(pd)
        else:
            inner_diffs.append(pd)

    mean_block = float(np.mean(blocks))
    red_pct = (1.0 - mean_block / max(1e-6, b0_blockiness)) * 100.0 if b0_blockiness > 1e-6 else 0.0
    flicker_ratio = float(np.mean(pred_diffs) / max(1e-6, np.mean(gt_diffs))) if pred_diffs else 1.0
    seam_ratio = float(np.mean(seam_diffs) / max(1e-6, np.mean(inner_diffs))) if (seam_diffs and inner_diffs) else 1.0
    video_dur = max(1e-6, n / fps)

    return MethodMetrics(
        name=name,
        elapsed_s=round(elapsed_s, 2),
        rtf=round(elapsed_s / video_dur, 2),
        audio_preserved=audio_preserved,
        mask_psnr=round(float(np.mean(m_psnrs)), 2),
        mask_ssim=round(float(np.mean(m_ssims)), 4),
        blockiness_score=round(mean_block, 3),
        blockiness_reduction_pct=round(red_pct, 1),
        sharpness_ratio=round(float(np.mean(sharp_ratios)), 3),
        boundary_mae=round(float(np.mean(b_maes)) if b_maes else 0.0, 2),
        bg_psnr=round(float(np.mean(u_psnrs)) if u_psnrs else 100.0, 2),
        bg_mae=round(float(np.mean(u_maes)) if u_maes else 0.0, 3),
        temporal_flicker_ratio=round(flicker_ratio, 3),
        window_seam_ratio=round(seam_ratio, 3),
    )


def _label_tile(img_rgb: np.ndarray, label: str) -> np.ndarray:
    pil = Image.fromarray(img_rgb.copy())
    draw = ImageDraw.Draw(pil)
    draw.rectangle([0, 0, min(pil.width, max(140, len(label) * 8 + 16)), 22], fill=(0, 0, 0))
    draw.text((6, 5), label, fill=(255, 255, 255))
    return np.array(pil, dtype=np.uint8)


def save_comparison_artifacts(
    out_dir: Path,
    panels: list[tuple[str, list[np.ndarray]]],
    bbox: BBox,
    fps: float,
) -> tuple[str, str]:
    """Save a labeled side-by-side comparison PNG (full + zoomed ROI) and MP4."""
    n = min(len(frames) for _, frames in panels)
    mid = n // 2

    # 1. Keyframe PNG: row 1 = full frames, row 2 = zoomed mosaic ROI
    full_tiles = []
    roi_tiles = []
    target_h, target_w = panels[0][1][0].shape[:2]
    for label, frames in panels:
        f = frames[mid]
        full_tiles.append(_label_tile(f, label))
        crop = f[bbox.y1 : bbox.y2, bbox.x1 : bbox.x2]
        zoomed = np.array(Image.fromarray(crop).resize((target_w, target_h), Image.NEAREST), dtype=np.uint8)
        roi_tiles.append(_label_tile(zoomed, f"{label} (ROI zoom)"))

    grid = np.concatenate([np.concatenate(full_tiles, axis=1), np.concatenate(roi_tiles, axis=1)], axis=0)
    png_path = out_dir / "comparison.png"
    Image.fromarray(grid).save(png_path)

    # 2. Side-by-side MP4 (full frames)
    vid_frames = [np.concatenate([_label_tile(frames[i], label) for label, frames in panels], axis=1) for i in range(n)]
    mp4_path = out_dir / "comparison.mp4"
    encode_frames_with_audio(vid_frames, str(mp4_path), fps=fps, audio_source_path=None, crf=16)
    return str(png_path), str(mp4_path)


def format_markdown_report(
    clip_path: str,
    bbox: BBox,
    block_size: int,
    detector_metrics: DetectorMetrics | None,
    results: list[MethodMetrics],
) -> str:
    lines = [
        "# Demosaic Evaluation Report",
        "",
        f"- **Source clip**: `{clip_path}`",
        f"- **Mosaic bbox**: `({bbox.x1}, {bbox.y1}, {bbox.x2}, {bbox.y2})`, `block_size={block_size}`",
        "",
    ]
    if detector_metrics is not None:
        lines.extend(
            [
                "## 1. Built-in Grid Detector Audit",
                "",
                "| IoU | Recall | Precision | Clean-Frame FP Rate |",
                "|---:|---:|---:|---:|",
                f"| {detector_metrics.iou:.3f} | {detector_metrics.recall:.3f} | {detector_metrics.precision:.3f} | {detector_metrics.clean_fp_rate:.4f} |",
                "",
            ]
        )

    lines.extend(
        [
            "## 2. Three-Zone Restoration & Fidelity Benchmark",
            "",
            "| Method | Mask PSNR (dB) | Mask SSIM | Blockiness ↓ | Block Red. (%) | Sharpness Ratio | Boundary MAE ↓ | BG PSNR (dB) | Flicker Ratio | Seam Ratio | Time (s) | RTF | Audio |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for r in results:
        lines.append(
            f"| {r.name} | {r.mask_psnr:.2f} | {r.mask_ssim:.4f} | {r.blockiness_score:.3f} | "
            f"{r.blockiness_reduction_pct:+.1f}% | {r.sharpness_ratio:.3f} | {r.boundary_mae:.2f} | "
            f"{r.bg_psnr:.2f} | {r.temporal_flicker_ratio:.3f} | {r.window_seam_ratio:.3f} | "
            f"{r.elapsed_s:.1f} | {r.rtf:.1f}x | {'OK' if r.audio_preserved else 'NO'} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Honest three-zone benchmark for ltx-2-mlx video demosaicing.")
    p.add_argument("--clean-video", required=True, help="Clean ground-truth video (.mp4)")
    p.add_argument("--output-dir", required=True, help="Directory for report.json, report.md, comparison.{png,mp4}")
    p.add_argument("--model", default="models/ltx-2.5-mlx-q8", help="LTX-2.5/2.3 MLX model directory")
    p.add_argument("--lora", default="models/kukkiri/ltx-v1/kiyo-ltx-v1-lora.safetensors", help="Demosaic IC-LoRA path")
    p.add_argument("--lora-strength", type=float, default=1.0, help="LoRA strength (default: 1.0)")
    p.add_argument(
        "--prompt-embeddings",
        default="models/kukkiri/ltx-v1/kiyo-ltx-v1-prompt.safetensors",
        help="Optional precomputed prompt embeddings safetensors",
    )
    p.add_argument("--bbox", default="0.3,0.3,0.7,0.7", help="Mosaic bbox 'x1,y1,x2,y2' (pixel or normalized)")
    p.add_argument("--block-size", type=int, default=16, help="Synthetic mosaic block size (default: 16)")
    p.add_argument("--blur-sigma", type=float, default=0.0, help="Optional Gaussian blur on mosaic (default: 0)")
    p.add_argument("--roi-size", type=int, default=512, help="ROI diffusion resolution (default: 512)")
    p.add_argument("--window-frames", type=int, default=17, help="Temporal window size (8k+1, default: 17)")
    p.add_argument("--overlap-frames", type=int, default=4, help="Overlap frames (default: 4)")
    p.add_argument("--steps", nargs="+", type=int, default=[2, 4], help="Step counts to test for Ours (default: 2 4)")
    p.add_argument("--max-frames", type=int, default=17, help="Max frames to evaluate (default: 17)")
    p.add_argument("--low-ram", action="store_true", help="Enable --low-ram block streaming")
    p.add_argument("--skip-b2", action="store_true", help="Skip B2 (base-model no-LoRA ablation)")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load clean GT video & synthesize mosaiced input B0
    gt_frames, info = decode_video_frames_rgb(args.clean_video, max_frames=args.max_frames)
    fps = float(info.fps or 24.0)
    has_audio = bool(info.has_audio)
    h, w = gt_frames[0].shape[:2]
    box = parse_bbox(args.bbox, frame_width=w, frame_height=h)
    gt_mask = mask_from_bbox(box, frame_height=h, frame_width=w)

    mosaiced_frames = apply_mosaic_to_frames(gt_frames, box, block_size=args.block_size, blur_sigma=args.blur_sigma)
    b0_mp4 = out_dir / "b0_mosaiced.mp4"
    encode_frames_with_audio(
        mosaiced_frames,
        str(b0_mp4),
        fps=fps,
        audio_source_path=args.clean_video if has_audio else None,
        crf=16,
    )
    # Re-decode B0 so all methods start from the exact same H.264 encoded mosaiced input
    b0_frames, _ = decode_video_frames_rgb(str(b0_mp4), max_frames=len(gt_frames))

    # 2. Detector audit
    det_metrics = evaluate_detector(gt_frames, b0_frames, gt_mask)
    print(
        f"[Detector] IoU={det_metrics.iou:.3f} Recall={det_metrics.recall:.3f} Prec={det_metrics.precision:.3f} CleanFP={det_metrics.clean_fp_rate:.4f}"
    )

    stride = max(1, args.window_frames - args.overlap_frames)
    m_bool = gt_mask >= 0.5
    b0_blockiness = float(np.mean([_blockiness_score(f, m_bool) for f in b0_frames]))

    results: list[MethodMetrics] = []
    panels: list[tuple[str, list[np.ndarray]]] = [("GT (Clean)", gt_frames), ("B0 (Mosaic)", b0_frames)]

    # B0 metrics
    results.append(
        compute_method_metrics(
            "B0 (Mosaic)",
            b0_frames,
            gt_frames,
            gt_mask,
            b0_blockiness=b0_blockiness,
            elapsed_s=0.0,
            fps=fps,
            audio_preserved=has_audio,
            window_stride=stride,
        )
    )

    # B1 classical Gaussian deblock baseline
    t0 = time.time()
    b1_frames = build_classical_deblock_baseline(b0_frames, gt_mask, blur_sigma=max(2.0, args.block_size / 4.0))
    b1_elapsed = time.time() - t0
    results.append(
        compute_method_metrics(
            "B1 (Gauss Deblock)",
            b1_frames,
            gt_frames,
            gt_mask,
            b0_blockiness=b0_blockiness,
            elapsed_s=b1_elapsed,
            fps=fps,
            audio_preserved=has_audio,
            window_stride=stride,
        )
    )
    panels.append(("B1 (Blur)", b1_frames))

    prompt_emb = args.prompt_embeddings if Path(args.prompt_embeddings).exists() else None
    bbox_str = f"{box.x1},{box.y1},{box.x2},{box.y2}"

    # B2: Base LTX-2.5 without LoRA (ablation)
    if not args.skip_b2:
        b2_mp4 = out_dir / "b2_base_nolora.mp4"
        t0 = time.time()
        pipe_b2 = DemosaicPipeline(model_dir=args.model, lora_paths=[], low_ram_streaming=args.low_ram)
        pipe_b2.restore(
            input_path=str(b0_mp4),
            output_path=str(b2_mp4),
            bbox=bbox_str,
            roi_size=args.roi_size,
            window_frames=args.window_frames,
            overlap_frames=args.overlap_frames,
            prompt_embeddings_path=prompt_emb,
            stage1_steps=args.steps[0],
            crf=16,
        )
        b2_elapsed = time.time() - t0
        b2_frames, b2_info = decode_video_frames_rgb(str(b2_mp4), max_frames=len(gt_frames))
        results.append(
            compute_method_metrics(
                f"B2 (Base no-LoRA, {args.steps[0]}st)",
                b2_frames,
                gt_frames,
                gt_mask,
                b0_blockiness=b0_blockiness,
                elapsed_s=b2_elapsed,
                fps=fps,
                audio_preserved=(not has_audio) or bool(b2_info.has_audio),
                window_stride=stride,
            )
        )
        panels.append(("B2 (No-LoRA)", b2_frames))

    # Ours: kiyo-ltx-v1 LoRA at each requested step count
    if Path(args.lora).exists():
        for steps in args.steps:
            ours_mp4 = out_dir / f"ours_kiyo_{steps}st.mp4"
            t0 = time.time()
            pipe = DemosaicPipeline(
                model_dir=args.model,
                lora_paths=[(args.lora, args.lora_strength)],
                low_ram_streaming=args.low_ram,
            )
            pipe.restore(
                input_path=str(b0_mp4),
                output_path=str(ours_mp4),
                bbox=bbox_str,
                roi_size=args.roi_size,
                window_frames=args.window_frames,
                overlap_frames=args.overlap_frames,
                prompt_embeddings_path=prompt_emb,
                stage1_steps=steps,
                crf=16,
            )
            elapsed = time.time() - t0
            ours_frames, ours_info = decode_video_frames_rgb(str(ours_mp4), max_frames=len(gt_frames))
            label = f"Ours (kiyo, {steps}st)"
            results.append(
                compute_method_metrics(
                    label,
                    ours_frames,
                    gt_frames,
                    gt_mask,
                    b0_blockiness=b0_blockiness,
                    elapsed_s=elapsed,
                    fps=fps,
                    audio_preserved=(not has_audio) or bool(ours_info.has_audio),
                    window_stride=stride,
                )
            )
            panels.append((f"Ours ({steps}st)", ours_frames))

    png_path, mp4_path = save_comparison_artifacts(out_dir, panels, box, fps=fps)
    report_md = format_markdown_report(args.clean_video, box, args.block_size, det_metrics, results)
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")
    (out_dir / "report.json").write_text(
        json.dumps(
            {
                "clean_video": args.clean_video,
                "bbox": asdict(box),
                "block_size": args.block_size,
                "detector": asdict(det_metrics),
                "results": [asdict(r) for r in results],
                "comparison_png": png_path,
                "comparison_mp4": mp4_path,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n" + report_md)
    print(f"Artifacts saved to: {out_dir}")


if __name__ == "__main__":
    main()
