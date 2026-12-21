"""Stratified 1,000-sample local Clean + Sim-to-Real visual degradation stress benchmark."""
import argparse
from collections import defaultdict
import io
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def make_stratified_subset(test_jsonl: Path, out_jsonl: Path, n_samples: int = 1000, seed: int = 42):
    rows = [json.loads(l) for l in test_jsonl.read_text(encoding="utf8").splitlines() if l.strip()]
    rng = random.Random(seed)
    by_fam = defaultdict(list)
    for r in rows:
        by_fam[r["meta"].get("family", "unknown")].append(r)
    chosen = []
    # Keep proportional family counts (at least all available for small families like SFP/DE9/VGA).
    total = len(rows)
    for fam in sorted(by_fam):
        pool = list(by_fam[fam])
        rng.shuffle(pool)
        k = max(min(len(pool), 25), round(len(pool) / total * n_samples))
        chosen.extend(pool[:k])
    rng.shuffle(chosen)
    chosen = chosen[:n_samples]
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen), encoding="utf8")
    return chosen


def degrade_sim2real(img: Image.Image, rng: random.Random, np_rng: np.random.Generator, severity: str = "moderate"):
    """Apply realistic wrist-camera Sim-to-Real photometric + optical + compression degradations.
    Preserves pixel geometry (no crop/warp) so original plug/socket keypoints remain exact.
    """
    im = img.convert("RGB")
    if severity == "hard":
        b_rng, c_rng, s_rng = (0.45, 1.65), (0.55, 1.60), (0.35, 1.65)
        wb_gain = (0.78, 1.25)
        blur_max, noise_max, jpeg_lo, jpeg_hi = 2.0, 18.0, 22, 65
        glare_prob, occ_prob = 0.45, 0.35
    else:  # moderate: typical RealSense / industrial USB wrist camera domain gap
        b_rng, c_rng, s_rng = (0.60, 1.45), (0.65, 1.45), (0.50, 1.50)
        wb_gain = (0.85, 1.18)
        blur_max, noise_max, jpeg_lo, jpeg_hi = 1.4, 12.0, 35, 80
        glare_prob, occ_prob = 0.30, 0.20

    # 1. Exposure / contrast / saturation jitter
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(*b_rng))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(*c_rng))
    im = ImageEnhance.Color(im).enhance(rng.uniform(*s_rng))

    # 2. White balance / color temperature + gamma + sensor shot/read noise + optional lens glare/shadow
    arr = np.asarray(im, dtype=np.float32)
    gains = np.array([rng.uniform(*wb_gain), rng.uniform(0.92, 1.08), rng.uniform(*wb_gain)], dtype=np.float32)
    arr = arr * gains[None, None, :]
    gamma = rng.uniform(0.75, 1.35) if severity == "moderate" else rng.uniform(0.60, 1.55)
    arr = np.clip(arr / 255.0, 0.0, 1.0) ** gamma * 255.0

    h, w, _ = arr.shape
    if rng.random() < glare_prob:
        # Radial specular flare or soft directional lighting gradient
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        rad = rng.uniform(0.15 * w, 0.55 * w)
        yy, xx = np.ogrid[:h, :w]
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad * rad)).astype(np.float32)
        strength = rng.uniform(-70.0, 95.0)
        arr = arr + blob[:, :, None] * strength

    sigma = rng.uniform(2.0, noise_max)
    arr = arr + np_rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    im = Image.fromarray(arr, mode="RGB")

    # 3. Optical defocus / slight motion blur
    if rng.random() < 0.70:
        im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, blur_max)))

    # 4. Small random peripheral occlusion/wire shadow (away from exact image center? random box)
    if rng.random() < occ_prob:
        arr2 = np.asarray(im, dtype=np.uint8).copy()
        bw, bh = rng.randint(24, 96), rng.randint(24, 72)
        x0, y0 = rng.randint(0, w - bw), rng.randint(0, h - bh)
        val = rng.randint(0, 240)
        alpha = rng.uniform(0.45, 0.90)
        arr2[y0:y0 + bh, x0:x0 + bw] = (
            arr2[y0:y0 + bh, x0:x0 + bw].astype(np.float32) * (1.0 - alpha) + val * alpha
        ).astype(np.uint8)
        im = Image.fromarray(arr2, mode="RGB")

    # 5. Industrial camera H.264 / MJPEG compression artifacts
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=rng.randint(jpeg_lo, jpeg_hi))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def build_stress_dataset(rows, image_root: Path, out_root: Path, severity: str, seed: int):
    out_img_dir = out_root / f"sim2real_{severity}_images"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_rows = []
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    for idx, r in enumerate(rows):
        src = image_root / r["image"]
        dst_rel = f"sim2real_{severity}_images/{idx:05d}.jpg"
        dst = out_root / dst_rel
        with Image.open(src) as im:
            deg = degrade_sim2real(im, rng, np_rng, severity=severity)
            deg.save(dst, quality=95)
        nr = dict(r)
        nr["image"] = dst_rel
        out_rows.append(nr)
    out_jsonl = out_root / f"sim2real_{severity}_qwen.jsonl"
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf8")
    return out_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test-jsonl", type=Path, required=True)
    p.add_argument("--image-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--n-samples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    clean_jsonl = args.out_root / "stratified_1k_clean.jsonl"
    rows = make_stratified_subset(args.test_jsonl, clean_jsonl, n_samples=args.n_samples, seed=args.seed)
    mod_jsonl = build_stress_dataset(rows, args.image_root, args.out_root, severity="moderate", seed=args.seed + 101)
    hard_jsonl = build_stress_dataset(rows, args.image_root, args.out_root, severity="hard", seed=args.seed + 202)
    print(f"Prepared 1k benchmark sets:\n  clean: {clean_jsonl}\n  moderate: {mod_jsonl}\n  hard: {hard_jsonl}", flush=True)


if __name__ == "__main__":
    main()
