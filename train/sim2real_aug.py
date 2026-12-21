"""Online Sim-to-Real photometric + exact float-pixel geometric augmentation for B1 wrist insertion."""
import io
import json
import math
import random
import zlib

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def _clamp_1000(val: float) -> int:
    return max(0, min(1000, round(val)))


def _rotate_point_ccw(x: float, y: float, cx: float, cy: float, angle_deg: float):
    """Forward image-space coordinates of (x, y) under PIL Image.rotate(angle_deg, center=(cx, cy)).
    In PIL image coordinates (+x right, +y down), positive angle_deg rotates visually CCW.
    """
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    dx, dy = x - cx, y - cy
    nx = cx + dx * c + dy * s
    ny = cy - dx * s + dy * c
    return nx, ny


def _rect_inside_rotated_source(x0: float, y0: float, wc: float, hc: float, W: int, H: int, angle_deg: float) -> bool:
    """Check all 4 corners of crop [x0, x0+wc] x [y0, y0+hc] map strictly inside [1, W-1] x [1, H-1]
    in the unrotated source image (guarantees zero black-border padding pixels).
    """
    cx, cy = W * 0.5, H * 0.5
    corners = [(x0, y0), (x0 + wc, y0), (x0, y0 + hc), (x0 + wc, y0 + hc)]
    for px, py in corners:
        # Inverse of CCW rotation by +angle_deg is rotation by -angle_deg
        sx, sy = _rotate_point_ccw(px, py, cx, cy, -angle_deg)
        if not (1.0 <= sx <= W - 1.0 and 1.0 <= sy <= H - 1.0):
            return False
    return True


def apply_exact_geometry(
    img: Image.Image,
    tip_px,
    sock_px,
    rng: random.Random,
    *,
    allow_roll: bool = True,
    max_roll_deg: float = 12.0,
    min_crop_scale: float = 0.74,
    keypoint_margin: float = 24.0,
):
    """Apply aspect-preserving 4:3 crop/zoom and optional small in-plane camera roll.

    Physics guarantees:
    - Operates strictly on raw floating-point pixel coordinates (W x H), never on rounded 1000-grid ints.
    - Aspect ratio W:H is preserved exactly -> mating-plane relative yaw_deg is physically invariant.
    - Camera roll around the optical axis preserves plug-to-socket relative yaw_deg exactly.
    - Zero black-border pixels via analytical inverse corner check.
    - Never clamps out-of-bounds keypoints: rejects invalid samples and falls back cleanly.
    """
    W, H = img.size
    tx, ty = float(tip_px[0]), float(tip_px[1])
    sx, sy = float(sock_px[0]), float(sock_px[1])
    cx, cy = W * 0.5, H * 0.5

    angle_deg = rng.uniform(-max_roll_deg, max_roll_deg) if (allow_roll and rng.random() < 0.35) else 0.0
    a = abs(math.radians(angle_deg))
    # Analytical upper bound on centered aspect-preserving crop scale with zero black corners.
    s_max = min(
        W / (W * math.cos(a) + H * math.sin(a)),
        H / (W * math.sin(a) + H * math.cos(a)),
    ) - 0.01
    if s_max < min_crop_scale:
        angle_deg = 0.0
        s_max = 1.0

    r_tx, r_ty = _rotate_point_ccw(tx, ty, cx, cy, angle_deg)
    r_sx, r_sy = _rotate_point_ccw(sx, sy, cx, cy, angle_deg)

    for _ in range(10):
        scale = rng.uniform(min_crop_scale, min(1.0, s_max))
        if abs(angle_deg) < 1e-3 and scale > 0.995:
            return img, [tx, ty], [sx, sy], False
        wc = scale * W
        hc = scale * H
        # Compute feasible x0, y0 ranges that keep both keypoints inside margin after resize.
        m_x = keypoint_margin * scale
        m_y = keypoint_margin * scale
        lo_x = max(0.0, max(r_tx, r_sx) - (wc - m_x))
        hi_x = min(W - wc, min(r_tx, r_sx) - m_x)
        lo_y = max(0.0, max(r_ty, r_sy) - (hc - m_y))
        hi_y = min(H - hc, min(r_ty, r_sy) - m_y)
        if lo_x > hi_x or lo_y > hi_y:
            continue
        x0 = rng.uniform(lo_x, hi_x)
        y0 = rng.uniform(lo_y, hi_y)
        if abs(angle_deg) > 1e-3 and not _rect_inside_rotated_source(x0, y0, wc, hc, W, H, angle_deg):
            continue

        # Exact affine transform mapping output pixel (u, v) -> source pixel (src_x, src_y)
        # in a single bicubic resample (faster and sharper than rotate + crop + resize).
        # Forward: p_rot = R(+theta)(p_src - c) + c;  p_out = (p_rot - (x0, y0)) * (1/scale)
        # Inverse: p_rot = scale * p_out + (x0, y0); p_src = R(-theta)(p_rot - c) + c
        rad = math.radians(-angle_deg)
        cos_n, sin_n = math.cos(rad), math.sin(rad)
        # p_src_x = cx + (scale*u + x0 - cx)*cos_n + (scale*v + y0 - cy)*sin_n
        # p_src_y = cy - (scale*u + x0 - cx)*sin_n + (scale*v + y0 - cy)*cos_n
        a0 = scale * cos_n
        b0 = scale * sin_n
        c0 = cx + (x0 - cx) * cos_n + (y0 - cy) * sin_n
        d0 = -scale * sin_n
        e0 = scale * cos_n
        f0 = cy - (x0 - cx) * sin_n + (y0 - cy) * cos_n

        out_img = img.transform(
            (W, H),
            Image.Transform.AFFINE,
            (a0, b0, c0, d0, e0, f0),
            resample=Image.Resampling.BICUBIC,
        )
        new_tx = (r_tx - x0) * (W / wc)
        new_ty = (r_ty - y0) * (H / hc)
        new_sx = (r_sx - x0) * (W / wc)
        new_sy = (r_sy - y0) * (H / hc)
        if not (
            keypoint_margin - 1.0 <= new_tx <= W - keypoint_margin + 1.0
            and keypoint_margin - 1.0 <= new_ty <= H - keypoint_margin + 1.0
            and keypoint_margin - 1.0 <= new_sx <= W - keypoint_margin + 1.0
            and keypoint_margin - 1.0 <= new_sy <= H - keypoint_margin + 1.0
        ):
            continue
        return out_img, [new_tx, new_ty], [new_sx, new_sy], True

    return img, [tx, ty], [sx, sy], False


def _apply_motion_blur_np(arr: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    """Fast vectorized directional linear motion blur via shifted averaging (no SciPy/OpenCV needed)."""
    if length <= 1:
        return arr
    rad = math.radians(angle_deg)
    dx, dy = math.cos(rad), math.sin(rad)
    h, w, _ = arr.shape
    acc = np.zeros_like(arr, dtype=np.float32)
    half = (length - 1) * 0.5
    for k in range(length):
        t = k - half
        sx = int(round(t * dx))
        sy = int(round(t * dy))
        # Clamp-edge shift
        ys = np.clip(np.arange(h) - sy, 0, h - 1)
        xs = np.clip(np.arange(w) - sx, 0, w - 1)
        acc += arr[ys[:, None], xs[None, :]]
    return acc / float(length)


def _apply_s_curve(arr01: np.ndarray, strength: float) -> np.ndarray:
    """Smooth camera ISP tone curve (positive = S-curve higher midtone contrast, negative = flat/log)."""
    if abs(strength) < 1e-3:
        return arr01
    # Blend linear with smoothstep-like curve
    s_curve = arr01 * arr01 * (3.0 - 2.0 * arr01)
    if strength >= 0:
        return arr01 * (1.0 - strength) + s_curve * strength
    # Inverse (compressed dynamic range / hazy flat camera look)
    flat = 0.5 + (arr01 - 0.5) * (1.0 + 0.5 * strength)
    return np.clip(flat, 0.0, 1.0)


def apply_photometric_sim2real(
    img: Image.Image,
    tip_px,
    sock_px,
    rng: random.Random,
    np_rng: np.random.Generator,
    severity: str,
) -> Image.Image:
    """Physically broad industrial wrist-camera ISP, optical, sensor, lighting, and occlusion augmentations."""
    if severity == "clean":
        return img

    if severity == "mild":
        b_r, c_r, s_r = (0.78, 1.25), (0.80, 1.25), (0.72, 1.28)
        wb_r, gamma_r, scurve_r = (0.90, 1.12), (0.84, 1.20), (-0.25, 0.30)
        shot_max, read_max = 0.015, 6.0
        blur_prob, gauss_max, motion_max, down_prob, down_min = 0.45, 0.9, 3, 0.25, 0.72
        grad_prob, glare_prob, vig_prob, occ_prob = 0.35, 0.15, 0.25, 0.12
        comp_prob, q_lo, q_hi = 0.55, 55, 92
    elif severity == "moderate":
        b_r, c_r, s_r = (0.58, 1.48), (0.62, 1.48), (0.48, 1.52)
        wb_r, gamma_r, scurve_r = (0.82, 1.20), (0.70, 1.40), (-0.45, 0.55)
        shot_max, read_max = 0.035, 13.0
        blur_prob, gauss_max, motion_max, down_prob, down_min = 0.68, 1.5, 5, 0.40, 0.55
        grad_prob, glare_prob, vig_prob, occ_prob = 0.50, 0.32, 0.40, 0.25
        comp_prob, q_lo, q_hi = 0.75, 35, 82
    else:  # hard
        b_r, c_r, s_r = (0.40, 1.72), (0.50, 1.65), (0.30, 1.70)
        wb_r, gamma_r, scurve_r = (0.75, 1.28), (0.55, 1.65), (-0.60, 0.75)
        shot_max, read_max = 0.060, 20.0
        blur_prob, gauss_max, motion_max, down_prob, down_min = 0.80, 2.2, 7, 0.50, 0.45
        grad_prob, glare_prob, vig_prob, occ_prob = 0.65, 0.45, 0.50, 0.35
        comp_prob, q_lo, q_hi = 0.85, 20, 68

    im = img
    # 1. Resolution/demosaic aliasing degradation (downsample -> upsample)
    W, H = im.size
    if rng.random() < down_prob:
        factor = rng.uniform(down_min, 0.90)
        dw, dh = max(64, int(round(W * factor))), max(48, int(round(H * factor)))
        down_res = rng.choice((Image.Resampling.BILINEAR, Image.Resampling.BOX))
        up_res = rng.choice((Image.Resampling.BILINEAR, Image.Resampling.BICUBIC))
        im = im.resize((dw, dh), resample=down_res).resize((W, H), resample=up_res)

    # 2. Exposure / contrast / saturation
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(*b_r))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(*c_r))
    im = ImageEnhance.Color(im).enhance(rng.uniform(*s_r))

    # 3. Color temperature (WB) + mild channel bias + ISP gamma/S-curve + directional light/vignette/glare + Poisson-Gaussian noise
    arr = np.asarray(im, dtype=np.float32)
    gains = np.array([rng.uniform(*wb_r), rng.uniform(0.92, 1.08), rng.uniform(*wb_r)], dtype=np.float32)
    bias = np.array([rng.uniform(-8, 8), rng.uniform(-5, 5), rng.uniform(-8, 8)], dtype=np.float32)
    arr = arr * gains[None, None, :] + bias[None, None, :]

    arr01 = np.clip(arr / 255.0, 0.0, 1.0)
    arr01 = np.power(arr01, rng.uniform(*gamma_r))
    arr01 = _apply_s_curve(arr01, rng.uniform(*scurve_r))
    arr = arr01 * 255.0

    yy = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]

    if rng.random() < grad_prob:
        ang = rng.uniform(0.0, 2.0 * math.pi)
        grad = xx * math.cos(ang) + yy * math.sin(ang)
        amp = rng.uniform(12.0, 48.0 if severity != "hard" else 70.0)
        arr = arr + (grad * amp)[:, :, None]

    if rng.random() < vig_prob:
        r2 = xx * xx + yy * yy
        v_str = rng.uniform(0.10, 0.35 if severity != "hard" else 0.50)
        arr = arr * np.clip(1.0 - v_str * r2, 0.35, 1.0)[:, :, None]

    if rng.random() < glare_prob:
        gx = rng.uniform(-0.9, 0.9)
        gy = rng.uniform(-0.9, 0.9)
        rad = rng.uniform(0.22, 0.65)
        blob = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * rad * rad)).astype(np.float32)
        strength = rng.uniform(-55.0, 105.0)
        tint = np.array([rng.uniform(0.85, 1.15), rng.uniform(0.90, 1.10), rng.uniform(0.85, 1.15)], dtype=np.float32)
        arr = arr + blob[:, :, None] * (strength * tint[None, None, :])

    # Optical directional motion blur (in linear/float array) or Gaussian defocus blur
    use_motion = rng.random() < blur_prob
    if use_motion and rng.random() < 0.45:
        mlen = rng.choice([k for k in (3, 5, 7) if k <= motion_max])
        arr = _apply_motion_blur_np(arr, mlen, rng.uniform(0.0, 180.0))
        did_motion = True
    else:
        did_motion = False

    # Shot (signal-dependent) + read (Gaussian) sensor noise
    shot_k = rng.uniform(0.0, shot_max)
    read_sig = rng.uniform(1.0, read_max)
    if shot_k > 0.0 or read_sig > 0.0:
        sig_map = np.sqrt(np.maximum(arr, 0.0) * (shot_k * 255.0) + read_sig * read_sig)
        arr = arr + np_rng.normal(0.0, 1.0, size=arr.shape).astype(np.float32) * sig_map

    arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)

    # 4. Bounded local occlusion (never completely covers both or core 14px around plug/socket centers)
    if rng.random() < occ_prob:
        n_boxes = 1 if severity != "hard" else rng.choice((1, 2))
        pts = [(float(tip_px[0]), float(tip_px[1])), (float(sock_px[0]), float(sock_px[1]))]
        for _ in range(n_boxes):
            bw = rng.randint(20, 88)
            bh = rng.randint(20, 68)
            for _try in range(8):
                x0 = rng.randint(0, W - bw)
                y0 = rng.randint(0, H - bh)
                # Ensure box does not cover the exact core of plug or socket
                if any((x0 - 10 <= px <= x0 + bw + 10 and y0 - 10 <= py <= y0 + bh + 10) for px, py in pts):
                    continue
                alpha = rng.uniform(0.40, 0.90)
                color = np.array([rng.randint(0, 240) for _ in range(3)], dtype=np.float32)
                patch = arr[y0 : y0 + bh, x0 : x0 + bw].astype(np.float32)
                arr[y0 : y0 + bh, x0 : x0 + bw] = np.clip(
                    patch * (1.0 - alpha) + color[None, None, :] * alpha, 0, 255
                ).astype(np.uint8)
                break

    im = Image.fromarray(arr, mode="RGB")

    # Gaussian optical defocus blur (if blur selected and motion blur not already applied)
    if use_motion and not did_motion:
        im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, gauss_max)))

    # 5. Codec compression artifacts (JPEG or WebP)
    if rng.random() < comp_prob:
        buf = io.BytesIO()
        fmt = "JPEG" if rng.random() < 0.80 else "WEBP"
        im.save(buf, format=fmt, quality=rng.randint(q_lo, q_hi))
        buf.seek(0)
        im = Image.open(buf).convert("RGB")

    return im


def sample_severity(rng: random.Random, profile: str = "sim2real") -> str:
    """V1 (sim2real): 25% clean / 45% mild / 20% moderate / 10% hard.
    V2 (sim2real_v2): 20% clean / 35% mild / 25% moderate / 20% hard (2x hard exposure).
    """
    u = rng.random()
    if profile == "sim2real_v2":
        if u < 0.20:
            return "clean"
        if u < 0.55:
            return "mild"
        if u < 0.80:
            return "moderate"
        return "hard"
    if u < 0.25:
        return "clean"
    if u < 0.70:
        return "mild"
    if u < 0.90:
        return "moderate"
    return "hard"


def augment_b1_sample(
    img: Image.Image,
    meta: dict,
    rng: random.Random,
    np_rng: np.random.Generator,
    *,
    severity: str | None = None,
    profile: str = "sim2real",
    enable_geometry: bool = True,
):
    """Jointly augment PIL image and recompute exact B1 target JSON + metadata."""
    sev = severity if severity is not None else sample_severity(rng, profile=profile)
    tip_px = [float(meta["tip_px"][0]), float(meta["tip_px"][1])]
    sock_px = [float(meta["target_px"][0]), float(meta["target_px"][1])]
    yaw = float(meta["yaw_deg"])
    if meta.get("family") == "Hex":
        yaw = (yaw + 30.0) % 60.0 - 30.0

    out_img = img
    geom_applied = False
    if sev != "clean" and enable_geometry and rng.random() < 0.65:
        max_roll = 8.0 if sev == "mild" else (12.0 if sev == "moderate" else 15.0)
        min_scale = 0.82 if sev == "mild" else (0.76 if sev == "moderate" else 0.72)
        out_img, tip_px, sock_px, geom_applied = apply_exact_geometry(
            out_img,
            tip_px,
            sock_px,
            rng,
            allow_roll=True,
            max_roll_deg=max_roll,
            min_crop_scale=min_scale,
            keypoint_margin=24.0,
        )

    out_img = apply_photometric_sim2real(out_img, tip_px, sock_px, rng, np_rng, sev)

    W, H = out_img.size
    plug_1k = [_clamp_1000(tip_px[0] / W * 1000.0), _clamp_1000(tip_px[1] / H * 1000.0)]
    sock_1k = [_clamp_1000(sock_px[0] / W * 1000.0), _clamp_1000(sock_px[1] / H * 1000.0)]
    target_str = json.dumps({"plug": plug_1k, "socket": sock_1k, "yaw_deg": round(yaw)}, separators=(",", ":"))

    new_meta = dict(meta)
    if geom_applied:
        new_meta["resolution"] = [W, H]
        new_meta["tip_px"] = [round(tip_px[0], 4), round(tip_px[1], 4)]
        new_meta["target_px"] = [round(sock_px[0], 4), round(sock_px[1], 4)]
        new_meta["delta_px"] = [round(sock_px[0] - tip_px[0], 4), round(sock_px[1] - tip_px[1], 4)]
    return out_img, target_str, new_meta


def make_deterministic_rngs(key: str, seed: int = 20261219):
    """Build deterministic Python & NumPy RNGs from a stable string key (for fixed dev stress eval)."""
    h = zlib.crc32(f"{seed}:{key}".encode("utf8")) & 0xFFFFFFFF
    return random.Random(h), np.random.default_rng(h)
