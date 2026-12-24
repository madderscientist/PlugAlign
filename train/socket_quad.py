"""Physical opening squares for the mixed connector dataset. No Blender dependency on workers."""
import math

import numpy as np


# 2 * max(|x|, |y|) over the nominal entry contours in synth/src, before bevels.
# Index by the held plug: NEMA1 only uses the two blade slots even on a NEMA5 face.
OPENING_SIDE_MM = {
    "USB-A": 12.42, "USB-C": 8.72, "HDMI": 14.352, "DP": 16.64,
    "VGA": 18.81, "DE9": 18.81, "RJ45": 12.4, "SFP": 14.1,
    "XLR": 22.32, "DIN5": 22.32, "CEE": 48.0,  # Includes the barrel keyway.
    "NEMA1": 14.9, "NEMA5": 22.783, "BS1363": 36.28, "AS3112": 22.38,
    "T12": 23.683, "Schuko": 24.403, "GB2099_CN": 14.74,
    "IEC_C13": 23.16, "IEC_C7": 15.461, "IEC_C5": 17.15, "IEC_C19": 28.16,
    "XT60": 15.944, "Anderson": 15.08, "Deans_T": 10.81, "Phoenix_TB": 15.424,
    "SATA": 13.262, "SATA-Power": 23.422, "Molex4": 21.84, "ATX24": 49.964,
    "PCIe8": 16.364, "12VHPWR": 17.704, "JST-XH": 10.6,
    "USB-B": 8.19, "Micro-USB": 7.04, "Mini-USB": 6.99, "USB3-MicroB": 12.44,
    "DVI": 24.38, "Mini-DP": 7.69, "Mini-HDMI": 10.61, "Lightning": 6.95,
    "RJ11": 10.96, "TOSLINK": 6.73, "Mini-DIN": 9.72, "S-Video": 9.72,
    "LC-Duplex": 10.93, "SC-Fiber": 8.92, "ST-Fiber": 10.32, "MPO": 12.74,
    "FireWire": 10.48, "SCART": 41.67, "SD": 24.19, "MicroSD": 11.19,
    "FC-Fiber": 11.12, "E2000": 8.42, "USB3-B": 10.63, "Micro-HDMI": 6.02,
    "M12": 12.08, "M8": 8.08, "GX16": 12.22, "MIL5015": 33.22, "SpeakON": 19.614,
    "Europlug": 23.0, "Type-L": 23.24, "Type-N": 23.24, "Type-E": 25.64,
    "Type-K": 24.134, "Type-H": 24.627, "Type-D": 36.928, "NEMA-L21": 32.435,
    "OBD2": 39.295,
    # Include the J1772 latch slot and both CCS bores, not the guide plates or bolts.
    "EV-Type2": 55.329, "EV-J1772": 61.6, "EV-CCS": 80.728,
    "EV-GBT": 55.329, "EV-CHAdeMO": 70.329, "BNC": 13.35,
    "QSFP28": 18.9, "PinKey": 8.8,
}

CORNER_SIGNS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
IMAGE_CORNERS = ((0, 1000), (1000, 1000), (1000, 0), (0, 0))


def grid_point(point, resolution):
    return [round(v / size * 1000) for v, size in zip(point, resolution)]


def order_image_quad(corners, resolution):
    """Match a counterclockwise ring to BL, BR, TR, TL on the output grid."""
    grid = [grid_point(p, resolution) for p in corners]

    def cost(start):
        ring = grid[start:] + grid[:start]
        distance = sum((x - u) ** 2 + (y - v) ** 2 for (x, y), (u, v) in zip(ring, IMAGE_CORNERS))
        # Break diamond ties by the topmost, then leftmost TL, independent of the original start.
        return distance, ring[-1][1], ring[-1][0]

    i = min(range(4), key=cost)
    return corners[i:] + corners[:i]


def match_quad_corners(predicted, target):
    """Return the cyclic start minimizing the worst distance, and errors in target order."""
    candidates = [
        [math.dist(predicted[(i + start) % 4], point) for i, point in enumerate(target)]
        for start in range(4)
    ]
    return min(enumerate(candidates), key=lambda pair: max(pair[1]))


def quad_edge_stats_deg(predicted, target):
    """Return the mean and worst angle for the same minimum-mean cyclic match."""
    def directions(points):
        return [math.atan2(y - points[i-1][1], x - points[i-1][0]) for i, (x, y) in enumerate(points)]

    pred, gt = directions(predicted), directions(target)
    candidates = []
    for start in range(4):
        # Parallel lines have the same direction modulo pi.
        angles = [abs(math.remainder(pred[(i + start) % 4] - angle, math.pi)) for i, angle in enumerate(gt)]
        candidates.append((math.degrees(math.fsum(angles) / 4), math.degrees(max(angles))))

    # Opposite starts can have equal means up to roundoff but different worst edges.
    mean = min(avg for avg, _ in candidates)
    worst = min(peak for avg, peak in candidates if avg <= mean + 1e-12)
    return mean, worst


def project_opening(row):
    """Project the opening square into image order without rounding its pixel coordinates."""
    side = OPENING_SIDE_MM[row["family"]]
    yaw = math.radians(row["yaw_deg"])
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, s], [-s, c]])
    center = np.asarray(row["xy_mm"])
    xy = (CORNER_SIGNS * (side / 2)) @ rotation + center

    # Batched form of synth/src/direction.project. Blender's optical axis is -Z,
    # and both lens shifts use the sensor width, including the vertical shift.
    camera = np.asarray(row["camera_world_mm"])[:3]
    view = (np.column_stack((xy, np.zeros(4))) - camera[:, 3]) @ camera[:, :3]
    if np.any(view[:, 2] >= 0):
        raise ValueError(f"Opening corner behind camera: {row['family']} {row['image']}")
    w, h = row["resolution"]
    sx, sy = row["shift"]
    focal = w * row["focal_mm"] / row["sensor_mm"]
    pixels = [w / 2 - w * sx, h / 2 + w * sy] + view[:, :2] / view[:, 2:] * [-focal, focal]
    return order_image_quad(pixels.tolist(), row["resolution"])


def _diagonals(quad):
    """Solve A + t(C-A) = B + u(D-B). Strict interior crossing implies convexity."""
    (ax, ay), (bx, by), (cx, cy), (dx, dy) = quad
    vx, vy = cx - ax, cy - ay
    wx, wy = dx - bx, dy - by
    det = vx * wy - vy * wx
    if not det < 0:
        raise ValueError("Degenerate or reversed opening")
    t = ((bx - ax) * wy - (by - ay) * wx) / det
    u = ((bx - ax) * vy - (by - ay) * vx) / det
    if not (0 < t < 1 and 0 < u < 1):
        raise ValueError("Opening is not strictly convex")
    return [ax + t * vx, ay + t * vy], t, u


def quad_center(quad):
    """Pixel-only evaluation needs the diagonal intersection, not a homography."""
    return _diagonals(quad)[0]


def recover_alignment(plug, quad, side_mm):
    """Robot client: axis in pixels and correction in image-right/plane-up mm."""
    if not math.isfinite(side_mm) or side_mm <= 0:
        raise ValueError("Invalid opening side")
    center, t, u = _diagonals(quad)
    a, b, c, _ = np.column_stack((quad, np.ones(4)))
    # Rescale homogeneous vertices so opposite pairs sum to twice the center.
    x_axis = (1 - u) * b - (1 - t) * a
    y_axis = t * c - (1 - u) * b
    homography = np.column_stack((x_axis, y_axis, [*center, 1]))
    local, right = np.linalg.solve(homography, np.array([[*plug, 1], [1, 0, 0]]).T).T
    if local[2] <= 0:
        raise ValueError("Point is on or beyond the inferred plane horizon")
    delta = -local[:2] / local[2] * (side_mm / 2)
    # Defining +X by the image-right tangent cancels any cyclic shift of the corners.
    x, y = right[:2] / np.linalg.norm(right[:2])
    correction = [float(x * delta[0] + y * delta[1]), float(-y * delta[0] + x * delta[1])]
    if not all(map(math.isfinite, correction)):
        raise ValueError("Non-finite correction")
    return center, correction
