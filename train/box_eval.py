"""Pixel-space 2B Box scoring shared by Dev, Stress and offline evaluation."""
from bisect import bisect_right
from collections import Counter, defaultdict
import math
import statistics

from box_task import parse_prediction
from socket_quad import match_quad_corners, quad_center, quad_edge_stats_deg

PRIMARY_METRIC = "pass_centers_3px_3deg"
CENTER_PX = 3
YAW_DEG = 3
EDGE_DEG = 3
CORNER_PX = 5
BOX_CASES = ("both_pass", "edge_pass_center_fail", "center_pass_edge_fail", "both_fail", "unscorable")
FAILURES = ("invalid_json", "invalid_geometry", "plug", "socket", "yaw",
            "plug_socket", "plug_yaw", "socket_yaw", "plug_socket_yaw")
PIXEL_BINS = ("0-5px", "5-10px", "10-20px", "20-40px", "40-80px", "80-120px")
ANGLE_BINS = ("0-2deg", "2-5deg", "5-10deg", "10-20deg", "20-45deg")


def prediction_record(text, meta, target, image=None):
    w, h = meta["resolution"]

    def pixels(point):
        return [point[0] * w / 1000, point[1] * h / 1000]

    truth = meta["socket_quad_px"]
    record = {
        "image": image, "resolution": [w, h], "pred_text": text, "target": target,
        "family": meta["family"], "view_mode": meta["view_mode"],
        "pixel_bin": meta.get("pixel_bin", -1), "angle_bin": meta.get("angle_bin", -1),
        "occupied_neighbors": meta.get("occupied_neighbors"), "visible_rim": meta.get("visible_rim"),
        "gt_tip_px": meta["tip_px"], "gt_sock_px": meta["target_px"],
        "gt_quad_px": truth, "gt_yaw_deg": meta["yaw_deg"],
        "valid": False, "quad_center_edge_case": "unscorable",
    }
    pred = parse_prediction(text)
    if pred is None:
        record["failure"] = "invalid_json"
        return record

    # A malformed ring cannot invalidate an independently measurable tip or yaw.
    tip = pixels(pred["plug"])
    corners = [pixels(point) for point in pred["socket_quad"]]
    plug_err = math.dist(tip, meta["tip_px"])
    yaw_err = abs(pred["yaw_deg"] - meta["yaw_deg"])
    record.update(pred_tip_px=tip, pred_quad_px=corners, pred_yaw_deg=pred["yaw_deg"],
                  plug_err_px=plug_err, yaw_err_deg=yaw_err)
    try:
        center = pixels(quad_center(pred["socket_quad"]))
        if not (0 <= center[0] <= w and 0 <= center[1] <= h):
            raise ValueError("Off-image socket center")
    except ValueError as exc:
        record.update(failure="invalid_geometry", invalid_geometry=str(exc))
        return record

    socket_err = math.dist(center, meta["target_px"])
    failed = [name for name, error, limit in (
        ("plug", plug_err, CENTER_PX), ("socket", socket_err, CENTER_PX), ("yaw", yaw_err, YAW_DEG),
    ) if error > limit]
    record.update(valid=True, pred_sock_px=center, socket_err_px=socket_err, failure="_".join(failed) or None)

    # Corner matching and line directions are independent diagnostics, never a pose gate.
    shift, errors = match_quad_corners(corners, truth)
    edge, peak = quad_edge_stats_deg(corners, truth)
    if socket_err <= CENTER_PX:
        case = "both_pass" if edge <= EDGE_DEG else "center_pass_edge_fail"
    else:
        case = "edge_pass_center_fail" if edge <= EDGE_DEG else "both_fail"
    record.update(quad_match_shift=shift, corner_err_px=errors, quad_max_err_px=max(errors),
                  quad_edge_err_deg=edge, quad_edge_max_err_deg=peak, quad_center_edge_case=case)
    return record


def score_batch(texts, samples):
    return [
        prediction_record(text, row["meta"], row["target"], row["image"])
        for text, row in zip(texts, samples, strict=True)
    ]


def merge_rank_records(parts, rows):
    """Undo rows[rank::world_size] sharding and check identity, not just the total."""
    if not parts:
        raise ValueError("No evaluation results from any rank")
    records = list(rows)
    for rank, part in enumerate(parts):
        expected = len(range(rank, len(rows), len(parts)))
        if len(part) != expected:
            raise ValueError(f"Eval count mismatch on rank {rank}: {len(part)} != {expected}")
        records[rank::len(parts)] = part
    for i, (record, row) in enumerate(zip(records, rows, strict=True)):
        if record["image"] != row["image"]:
            raise ValueError(f"Eval image mismatch at row {i}: {record['image']} != {row['image']}")
    return records


def stats(values):
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return dict.fromkeys(("mean", "median", "p90", "p95", "p99", "max"))
    return {
        "mean": round(math.fsum(ordered) / n, 3),
        "median": round(statistics.median(ordered), 3),
        **{f"p{p}": round(ordered[n * p // 100], 3) for p in (90, 95, 99)},
        "max": round(ordered[-1], 3),
    }


def summarize_records(records):
    n = len(records)
    if not n:
        raise ValueError("No evaluation samples")
    failures = Counter(r["failure"] for r in records)
    cases = Counter(r["quad_center_edge_case"] for r in records)
    plug = [r["plug_err_px"] for r in records if "plug_err_px" in r]
    socket = [r["socket_err_px"] for r in records if "socket_err_px" in r]
    yaw = [r["yaw_err_deg"] for r in records if "yaw_err_deg" in r]
    edges = [r["quad_edge_err_deg"] for r in records if "quad_edge_err_deg" in r]
    corners = [r["quad_max_err_px"] for r in records if "quad_max_err_px" in r]
    corner_pass = sum(e <= CORNER_PX for e in corners)
    return {
        "count": n, "passed_count": failures[None], PRIMARY_METRIC: failures[None] / n,
        "pass_plug_3px": sum(e <= CENTER_PX for e in plug) / n,
        "pass_socket_3px": sum(e <= CENTER_PX for e in socket) / n,
        "pass_centers_3px": (failures[None] + failures["yaw"]) / n,
        "pass_yaw_3deg": sum(e <= YAW_DEG for e in yaw) / n,
        "plug_err_px": stats(plug), "socket_err_px": stats(socket), "yaw_err_deg": stats(yaw),
        "json_valid_rate": (n - failures["invalid_json"]) / n,
        "invalid_geometry": failures["invalid_geometry"],
        "plug_error_gt10px_count": sum(e > 10 for e in plug),
        "socket_error_gt10px_count": sum(e > 10 for e in socket),
        "yaw_error_gt45_count": sum(e > 45 for e in yaw),
        "quad_edge_err_deg": stats(edges),
        "quad_edge_max_err_deg": stats(r["quad_edge_max_err_deg"] for r in records if "quad_edge_max_err_deg" in r),
        "pass_quad_edge_3deg": sum(e <= EDGE_DEG for e in edges) / n,
        "pass_quad_center_3px_edge_3deg": cases["both_pass"] / n,
        "quad_center_edge_counts": {key: cases[key] for key in BOX_CASES},
        "corner_err_px": stats(e for r in records for e in r.get("corner_err_px", ())),
        "quad_max_err_px": stats(corners),
        "pass_quad_5px": corner_pass / n, "fail_quad_5px_count": n - corner_pass,
    }


def grouped_metrics(records):
    groups = defaultdict(lambda: defaultdict(list))
    near, boundary = [], []
    for r in records:
        groups["by_family"][r["family"]].append(r)
        groups["by_view_mode"][r["view_mode"]].append(r)
        for key, labels in (("pixel_bin", PIXEL_BINS), ("angle_bin", ANGLE_BINS)):
            idx = r[key]
            groups[f"by_{key}"][labels[idx] if 0 <= idx < len(labels) else "unknown"].append(r)
        if r["occupied_neighbors"] is not None:
            groups["by_neighbors"]["occupied" if r["occupied_neighbors"] else "empty"].append(r)
        visible = r["visible_rim"]
        if visible is not None:
            band = ("<25%", "25-50%", "50-75%", ">=75%")[bisect_right((0.25, 0.5, 0.75), visible)]
            groups["by_visible_rim"][band].append(r)
        if math.dist(r["gt_tip_px"], r["gt_sock_px"]) < 10:
            near.append(r)
        if abs(r["gt_yaw_deg"]) >= 44:
            boundary.append(r)
    return {
        **{name: {k: summarize_records(v) for k, v in sorted(group.items())} for name, group in groups.items()},
        "near_aligned_lt10px": summarize_records(near) if near else {"count": 0},
        "yaw_boundary_ge44deg": summarize_records(boundary) if boundary else {"count": 0},
    }


def build_detailed_report(records):
    failed = [r for r in records if r["failure"]]
    counts = Counter(r["failure"] for r in failed)

    def severity(r):
        if not r["valid"]:
            return math.inf
        return max(r["plug_err_px"] / CENTER_PX, r["socket_err_px"] / CENTER_PX, r["yaw_err_deg"] / YAW_DEG)

    return {
        "overall": summarize_records(records),
        "failure_breakdown": {"total_failed": len(failed), **{k: counts[k] for k in FAILURES}},
        "worst_cases": sorted(failed, key=severity, reverse=True)[:15],
        **grouped_metrics(records),
    }
