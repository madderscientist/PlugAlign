"""Build 1,000-image Unseen OOD Corruption suite on FROZEN Part 2 (strictly disjoint corruption families from training)."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageFilter, ImageOps


def apply_unseen_ood(img: Image.Image, rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
    """Apply camera/ISP corruptions strictly NOT present in sim2real_aug.py while preserving exact pixel geometry:
    1. Color-space hue/channel cross-talk matrix (simulates uncalibrated industrial sensor color filter array)
    2. Hard diagonal cast-shadow edge (robot arm / overhead gantry shadow across scene)
    3. Multiplicative speckle noise + impulse salt-and-pepper hot/dead sensor pixels
    4. Bit-depth posterization / banding (low-bit video grabber quantization)
    5. Aggressive unsharp-mask ringing / over-sharpening halo (consumer webcam ISP)
    """
    im = img.convert("RGB")
    W, H = im.size
    arr = np.asarray(im, dtype=np.float32)

    # 1. Sensor color cross-talk matrix (off-diagonal mixing + warm/cool cast)
    ct = rng.uniform(0.05, 0.16)
    M = np.array([
        [1.0 - ct, ct * 0.6, ct * 0.4],
        [ct * 0.3, 1.0 - ct * 0.6, ct * 0.3],
        [ct * 0.4, ct * 0.6, 1.0 - ct],
    ], dtype=np.float32)
    gains = np.array([rng.uniform(0.76, 1.24), rng.uniform(0.86, 1.14), rng.uniform(0.76, 1.24)], dtype=np.float32)
    arr = np.einsum("hwc,cd->hwd", arr, M) * gains[None, None, :]

    # 2. Sharp cast shadow across a random half-plane (simulates robot arm/wrist blocking overhead lamp)
    if rng.random() < 0.75:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        ang = rng.uniform(0.0, 2.0 * np.pi)
        nx, ny = np.cos(ang), np.sin(ang)
        cx = rng.uniform(0.2 * W, 0.8 * W)
        cy = rng.uniform(0.2 * H, 0.8 * H)
        signed = (xx - cx) * nx + (yy - cy) * ny
        softness = rng.uniform(8.0, 32.0)
        shadow_mask = 1.0 / (1.0 + np.exp(-signed / softness))
        dark_factor = rng.uniform(0.32, 0.65)
        atten = dark_factor + (1.0 - dark_factor) * shadow_mask
        arr = arr * atten[:, :, None]

    # 3. Multiplicative speckle noise
    speckle_std = rng.uniform(0.05, 0.15)
    arr = arr * (1.0 + np_rng.normal(0.0, speckle_std, size=arr.shape).astype(np.float32))
    arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)

    # 4. Impulse salt-and-pepper sensor pixels (0.3% - 1.5% pixels)
    sp_rate = rng.uniform(0.003, 0.015)
    u = np_rng.random((H, W))
    arr[u < sp_rate * 0.5] = 0
    arr[u > 1.0 - sp_rate * 0.5] = 255

    im = Image.fromarray(arr, mode="RGB")

    # 5. Low-bit posterization (4-6 bits) or aggressive unsharp-mask ISP ringing
    if rng.random() < 0.60:
        im = ImageOps.posterize(im, bits=rng.choice((4, 5, 6)))
    if rng.random() < 0.70:
        im = im.filter(ImageFilter.UnsharpMask(radius=rng.uniform(1.5, 3.5), percent=rng.randint(180, 350), threshold=2))

    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test-jsonl", type=Path, required=True)
    p.add_argument("--image-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--out-name", type=str, default="unseen_ood_1k.jsonl", help="Output manifest filename inside --out-root")
    p.add_argument("--source-tag", type=str, default="", help="Optional provenance tag (e.g. frozen_p2 or dev)")
    p.add_argument("--n-samples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261220)
    args = p.parse_args()

    rows = [json.loads(l) for l in args.test_jsonl.read_text(encoding="utf8").splitlines() if l.strip()]
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    by_fam = defaultdict(list)
    for r in rows:
        by_fam[r["meta"].get("family", "unknown")].append(r)
    fams = sorted(by_fam)
    floor_k = max(1, min(25, args.n_samples // max(1, len(fams))))
    chosen = []
    leftovers = []
    for fam in fams:
        pool = list(by_fam[fam])
        rng.shuffle(pool)
        target_k = min(len(pool), max(floor_k, round(len(pool) / len(rows) * args.n_samples)))
        take_floor = min(len(pool), floor_k)
        chosen.extend(pool[:take_floor])
        leftovers.extend(pool[take_floor:target_k])
    rng.shuffle(leftovers)
    if len(chosen) < args.n_samples:
        chosen.extend(leftovers[: args.n_samples - len(chosen)])
    rng.shuffle(chosen)
    chosen = chosen[: args.n_samples]

    img_dir = args.out_root / "ood_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    out_rows = []
    for idx, r in enumerate(chosen):
        src = args.image_root / r["image"]
        dst_rel = f"ood_images/{idx:05d}.png"
        with Image.open(src) as im:
            apply_unseen_ood(im, rng, np_rng).save(args.out_root / dst_rel)
        nr = dict(r)
        nr["image"] = dst_rel
        out_rows.append(nr)

    out_jsonl = args.out_root / args.out_name
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf8")
    provenance = {
        "source_jsonl": str(args.test_jsonl.resolve()),
        "image_root": str(args.image_root.resolve()),
        "source_tag": args.source_tag or args.test_jsonl.parent.name,
        "n_samples": len(out_rows),
        "n_families": len({r["meta"].get("family", "") for r in out_rows}),
        "seed": args.seed,
        "output_jsonl": args.out_name,
    }
    (args.out_root / "ood_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf8")
    print(f"Built {len(out_rows)} Unseen OOD samples ({provenance['n_families']} families) -> {out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
