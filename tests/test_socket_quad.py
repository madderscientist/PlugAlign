import json
import math
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "train"), str(ROOT / "synth/src")]
from box_eval import PRIMARY_METRIC, build_detailed_report, merge_rank_records, prediction_record, summarize_records
from box_task import target_json
from direction import project
from eval_local import parse_args as parse_eval_args, rescore_predictions
from prepare_qwen_dataset import build_sample, load_manifest
from recipes import SITES
from serve.server import parse_args as parse_server_args, parse_quad_prediction
from sim2real_aug import augment_sample
from socket_quad import OPENING_SIDE_MM, order_image_quad, quad_center, quad_edge_stats_deg, recover_alignment
from train_qwen35 import checkpoint_score


def test_server_and_eval_default_to_same_box_independent_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server = parse_server_args([])
    offline = parse_eval_args(["--test-jsonl", "test.jsonl", "--image-root", ".", "--out-dir", "out"])
    assert server.model_id == offline.model_id == "Qwen/Qwen3.5-2B"
    assert server.lora_dir == offline.lora_dir == ROOT / "local_eval/mixed_79_box_2b_r64_step020000_lora"
    assert server.cuda_graph and not offline.cuda_graph
    assert not parse_server_args(["--device", "cpu"]).cuda_graph
    assert not parse_server_args(["--no-cuda-graph"]).cuda_graph
    assert parse_server_args(["--model-id", "merged_model"]).lora_dir is None
    assert parse_server_args(["--lora-dir", "custom_lora"]).lora_dir == Path("custom_lora")


@pytest.fixture
def oblique_sample(tmp_path):
    row = {
        "image": "sample.png", "family": "USB-A", "resolution": [640, 480],
        "focal_mm": 36, "sensor_mm": 36, "shift": [0.03, -0.02],
        "camera_world_mm": [[1, 0, 0, 0], [0, 0.8, -0.6, -12], [0, 0.6, 0.8, 16], [0, 0, 0, 1]],
        "xy_mm": [2, -1], "yaw_deg": 30, "visible_rim": 0.4,
    }
    row["tip_px"] = list(project(row, 0, 0))
    row["target_px"] = list(project(row, *row["xy_mm"]))
    Image.new("RGB", (640, 480)).save(tmp_path / row["image"])
    return build_sample(row, tmp_path, tmp_path)


def test_image_order_off_image_corners_and_client_conversion(oblique_sample):
    assert OPENING_SIDE_MM.keys() == SITES.keys()
    row, meta = oblique_sample, oblique_sample["meta"]
    label = json.loads(row["target"])
    assert label == {
        "plug": [470, 473], "socket_quad": [[451, 1180], [1051, 667], [644, 147], [158, 408]], "yaw_deg": 30,
    }
    assert "side_mm" not in meta and "delta_image_mm" not in meta
    for i in range(4):
        quad = label["socket_quad"]
        shifted = json.dumps(dict(label, socket_quad=quad[i:] + quad[:i]))
        assert parse_quad_prediction(shifted) == label
        record = prediction_record(shifted, meta, row["target"])
        assert record["failure"] is None and record["quad_max_err_px"] < 0.41
        assert record["socket_err_px"] < 1
        quad = meta["socket_quad_px"]
        center, motion = recover_alignment(meta["tip_px"], quad[i:] + quad[:i], OPENING_SIDE_MM["USB-A"])
        np.testing.assert_allclose(center, meta["target_px"])
        np.testing.assert_allclose(motion, [2, -1])


def test_canonical_tie_and_augmented_image_order(oblique_sample, tmp_path):
    diamond = [[0, 5], [5, 10], [10, 5], [5, 0]]
    for i in range(4):
        assert order_image_quad(diamond[i:] + diamond[:i], [10, 10]) == diamond
    with Image.open(tmp_path / "sample.png") as img:
        _, label, meta = augment_sample(img, oblique_sample["meta"], random.Random(7),
                                        np.random.default_rng(7), severity="mild")
    assert label != oblique_sample["target"]
    assert parse_quad_prediction(label) == json.loads(label)
    np.testing.assert_allclose(quad_center(meta["socket_quad_px"]), meta["target_px"])
    assert prediction_record(label, meta, label)["failure"] is None


def test_pixel_distances_use_each_axis_and_do_not_cancel():
    meta = {
        "resolution": [640, 480], "family": "USB-A", "view_mode": "standard",
        "tip_px": [320, 240], "target_px": [320, 240], "yaw_deg": -44,
        "socket_quad_px": [[192, 336], [448, 336], [448, 144], [192, 144]],
    }
    target = target_json(meta)

    def score(dx, dy, yaw):
        pred = json.loads(target)
        pred["plug"] = [500 + dx, 500 + dy]
        pred["socket_quad"] = [[x + dx, y + dy] for x, y in pred["socket_quad"]]
        pred["yaw_deg"] = yaw
        return prediction_record(json.dumps(pred), meta, target)

    horizontal = score(5, 0, -44)
    vertical = score(0, 5, -41)
    flipped = score(0, 0, 44)
    assert horizontal["plug_err_px"] == pytest.approx(3.2)
    assert horizontal["failure"] == "plug_socket"
    assert vertical["socket_err_px"] == pytest.approx(2.4)
    assert vertical["failure"] is None
    assert flipped["yaw_err_deg"] == 88 and flipped["failure"] == "yaw"
    report = build_detailed_report([horizontal, vertical, flipped])
    assert report["overall"][PRIMARY_METRIC] == 1/3
    assert report["overall"]["pass_centers_3px"] == 2/3
    assert report["overall"]["pass_quad_5px"] == 1
    assert report["yaw_boundary_ge44deg"]["yaw_error_gt45_count"] == 1
    assert report["failure_breakdown"]["total_failed"] == 2
    assert report["worst_cases"] == [flipped, horizontal]


def test_pixel_scoring_needs_no_plane_or_correct_corner_scale():
    quad = [[100, 800], [900, 800], [600, 400], [400, 400]]
    meta = {
        "resolution": [1000, 1000], "family": "test", "view_mode": "standard", "socket_quad_px": quad,
        "tip_px": [500, 0], "target_px": [500, 480], "yaw_deg": 0,
    }
    target = target_json(meta)
    # The tip lies beyond this trapezoid's inferred plane horizon, but both image points exist.
    with pytest.raises(ValueError, match="horizon"):
        recover_alignment(meta["tip_px"], quad, 10)
    exact = prediction_record(target, meta, target)
    assert exact["failure"] is None and exact["socket_err_px"] == 0
    assert not any("_mm" in key or "delta_err" in key for key in exact)
    shifted = [[x + 3, y] for x, y in quad]
    boundary = json.dumps(dict(plug=[503, 0], socket_quad=shifted, yaw_deg=3))
    assert prediction_record(boundary, meta, target)["failure"] is None
    for first, expected in (([103, 804], 1), ([104, 804], 0)):
        text = json.dumps(dict(plug=[700, 0], socket_quad=quad[1:] + [first], yaw_deg=30))
        record = prediction_record(text, meta, target)
        assert record["quad_match_shift"] == 3
        assert summarize_records([record])["pass_quad_5px"] == expected


def test_invalid_contract_and_ring_stay_in_denominator(oblique_sample):
    meta, target = oblique_sample["meta"], oblique_sample["target"]
    pred = json.loads(target)
    corners = pred["socket_quad"]
    invalid = [
        "not JSON", '{"plug":[1,2],"socket":[3,4],"yaw_deg":0}',
        json.dumps(dict(pred, plug=[True, 500])), json.dumps(dict(pred, yaw_deg=46)),
        json.dumps(dict(pred, socket_quad=corners[::-1])),
        json.dumps(dict(pred, socket_quad=[corners[0]] * 4, yaw_deg=-45)),
    ]
    assert all(parse_quad_prediction(text) is None for text in invalid)
    records = [prediction_record(text, meta, target) for text in [target, *invalid]]
    report = build_detailed_report(records)
    summary = report["overall"]
    assert summary[PRIMARY_METRIC] == 1/7
    assert summary["pass_plug_3px"] == 3/7
    assert summary["pass_yaw_3deg"] == 2/7
    assert summary["json_valid_rate"] == 3/7
    assert summary["yaw_error_gt45_count"] == 1
    assert summary["quad_center_edge_counts"]["unscorable"] == 6
    assert report["failure_breakdown"]["invalid_json"] == 4
    assert report["failure_breakdown"]["invalid_geometry"] == 2
    assert report["by_visible_rim"]["25-50%"][PRIMARY_METRIC] == summary[PRIMARY_METRIC]


def test_box_diagnostics_do_not_veto_correct_centers_or_yaw():
    meta = {
        "resolution": [1000, 1000], "view_mode": "standard", "family": "test",
        "tip_px": [500, 500], "target_px": [500, 500], "yaw_deg": 0,
        "socket_quad_px": [[300, 700], [700, 700], [700, 300], [300, 300]],
    }
    target = target_json(meta)

    def score(points):
        text = json.dumps(dict(plug=[500, 500], socket_quad=points, yaw_deg=0))
        return prediction_record(text, meta, target)

    resized = [[200, 600], [800, 600], [800, 400], [200, 400]]
    tilted = [[280, 680], [680, 720], [720, 320], [320, 280]]
    for i in range(4):
        aligned = score(resized[i:] + resized[:i])
        assert aligned["quad_max_err_px"] > 100 and aligned["failure"] is None
        assert aligned["quad_center_edge_case"] == "both_pass"
    rotated = score(tilted)
    assert rotated["failure"] is None and rotated["quad_center_edge_case"] == "center_pass_edge_fail"
    assert rotated["quad_edge_err_deg"] == pytest.approx(math.degrees(math.atan(0.1)))
    shifted = score([[x + 4, y] for x, y in resized])
    assert shifted["quad_center_edge_case"] == "edge_pass_center_fail"
    both_wrong = score([[x + 4, y] for x, y in tilted])
    report = build_detailed_report([aligned, shifted, rotated, both_wrong, prediction_record("{}", meta, target)])
    assert report["overall"]["quad_center_edge_counts"] == {
        "both_pass": 1, "edge_pass_center_fail": 1, "center_pass_edge_fail": 1, "both_fail": 1, "unscorable": 1,
    }
    assert report["overall"][PRIMARY_METRIC] == 0.4
    assert report["overall"]["pass_quad_center_3px_edge_3deg"] == 0.2
    assert report["failure_breakdown"]["socket"] == 2
    assert rotated not in report["worst_cases"]


def test_equal_mean_edge_matches_prefer_the_smaller_peak():
    target = [[0, 10], [10, 10], [9, 0], [1, 0]]
    predicted = [[0, 10], [10, 10], [12, 0], [4, 0]]
    a, b, c = (math.degrees(math.atan(slope)) for slope in (0.2, 0.4, 0.1))
    for i in range(4):
        stats = quad_edge_stats_deg(predicted[i:] + predicted[:i], target)
        np.testing.assert_allclose(stats, [(a + b) / 4, max(a + c, b - c)])


def test_rescore_uses_raw_answer_and_rejects_mixed_manifests(oblique_sample, tmp_path):
    sample = oblique_sample
    path = tmp_path / "rows.jsonl"
    original = prediction_record(sample["target"], sample["meta"], sample["target"], sample["image"])
    archived = dict(original, valid=False, socket_err_px=999, pred_sock_px=[0, 0], delta_err_mm=12)
    del archived["resolution"]
    line = json.dumps(archived) + "\n"
    path.write_text(line)
    assert rescore_predictions(path) == [original]
    path.write_text(line * 2)
    with pytest.raises(ValueError, match="duplicate"):
        rescore_predictions(path)
    path.write_text(json.dumps(sample) + "\n" + json.dumps(dict(sample, prompt="different task")))
    with pytest.raises(ValueError, match="image-quad"):
        load_manifest(path)


def test_rank_merge_restores_predictions_and_checks_identity():
    rows = [{"image": f"{i}.png"} for i in range(5)]
    records = [dict(row, pred_text=str(i)) for i, row in enumerate(rows)]
    parts = [records[::2], records[1::2]]
    assert merge_rank_records(parts, rows) == records
    with pytest.raises(ValueError, match="No evaluation results"):
        merge_rank_records([], rows)
    with pytest.raises(ValueError, match="mismatch"):
        merge_rank_records([parts[0][::-1], parts[1]], rows)
    with pytest.raises(ValueError):
        merge_rank_records([parts[0][:-1], parts[1]], rows)


def test_checkpoint_selection_ignores_box_and_breaks_only_exact_ties_with_stress():
    a = {PRIMARY_METRIC: 14101/15000, f"stress_{PRIMARY_METRIC}": 1, "pass_quad_5px": 1}
    b = {PRIMARY_METRIC: 14102/15000, f"stress_{PRIMARY_METRIC}": 0, "pass_quad_5px": 0}
    assert checkpoint_score(b, True) > checkpoint_score(a, True)
    b[PRIMARY_METRIC] = a[PRIMARY_METRIC]
    assert checkpoint_score(b, True) < checkpoint_score(a, True)
    assert checkpoint_score(b, False) == checkpoint_score(a, False)
