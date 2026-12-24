from pathlib import Path
import sys
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "synth/tools"))
import cloud_views


def test_train_offset_moves_shards_and_frames_but_not_test(tmp_path, monkeypatch):
    monkeypatch.setenv("INSERT_JOB_SEED", "")
    monkeypatch.setattr(cloud_views, "hardware", lambda: (2, [("0", 4096)]))
    monkeypatch.setattr(cloud_views, "warmup_gpu_cache", Mock())
    monkeypatch.setattr(cloud_views, "BlenderWorker", Mock())
    published = []

    def capture(work, folder, dest, name, start, count):
        published.append((name, folder.relative_to(work).as_posix(), start, count))

    monkeypatch.setattr(cloud_views, "publish_shard", capture)
    monkeypatch.setattr(sys, "argv", [
        "cloud_views.py", "0", "--out", str(tmp_path), "--scratch", str(tmp_path),
        "--train-shard-start", "334", "--train-frames", "301", "--test-frames", "1",
        "--shard-size", "300", "--upload-workers", "1",
    ])
    cloud_views.main()
    assert published == [
        ("test_0000", "cloud_views/test/0000", 300000, 1),
        ("train_0334", "cloud_views/train/0334", 400200, 300),
        ("train_0335", "cloud_views/train/0335", 400500, 1),
    ]
