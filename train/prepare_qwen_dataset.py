"""Unpack synthesis shards and cache the original 2B Box manifests."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import time

from box_task import IMAGE_QUAD_PROMPT, SYSTEM_PROMPT, target_json
from socket_quad import OPENING_SIDE_MM, project_opening

SCHEMA_VERSION = "image-quad-v2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_tar_shards(tar_dir: Path):
    shards = []
    for p in sorted(tar_dir.glob("*.tar")):
        sha_file = tar_dir / (p.name + ".sha256")
        if not sha_file.is_file():
            continue
        expected = sha_file.read_text(encoding="utf8").strip().split()[0]
        shards.append((p, expected))
    return shards


def _dataset_fingerprint(shards, extra_tag: str = "") -> str:
    h = hashlib.sha256(extra_tag.encode("utf8"))
    for p, expected_sha in shards:
        h.update(f"{p.name}:{expected_sha}\n".encode("utf8"))
    return h.hexdigest()


RECIPE_KEYS = ("plug", "socket", "carrier", "plug_style", "socket_style", "gripper", "grasp_axis")


def _recipe_tuple(row: dict):
    if all(k in row for k in RECIPE_KEYS):
        return tuple(row[k] for k in RECIPE_KEYS)
    return None


def build_sample(row, shard_dir: Path, root_dir: Path):
    img_abs = (shard_dir / row["image"]).resolve()
    if not img_abs.is_file():
        raise FileNotFoundError(f"Missing image: {img_abs}")
    img_rel = img_abs.relative_to(root_dir.resolve()).as_posix()
    meta = {
        "resolution": row["resolution"],
        "tip_px": row["tip_px"],
        "target_px": row["target_px"],
        "socket_quad_px": project_opening(row),
        "yaw_deg": float(row["yaw_deg"]),
        "family": row["family"],
        "view_mode": row.get("view_mode", "standard"),
        "pixel_bin": row.get("pixel_bin", -1),
        "angle_bin": row.get("angle_bin", -1),
        "occupied_neighbors": int(row.get("occupied_neighbors", 0)),
        "total_neighbors": int(row.get("total_neighbors", 0)),
    }
    if "visible_rim" in row:
        meta["visible_rim"] = row["visible_rim"]
    return {
        "image": img_rel,
        "system": SYSTEM_PROMPT,
        "prompt": IMAGE_QUAD_PROMPT,
        "target": target_json(meta),
        "meta": meta,
    }


def load_manifest(path: Path, max_samples: int = 0):
    rows = []
    with path.open(encoding="utf8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            # Don't replicate the fixed prompt in every DataLoader worker.
            if (row.pop("system", None) != SYSTEM_PROMPT or row.pop("prompt", None) != IMAGE_QUAD_PROMPT
                    or "socket_quad_px" not in row["meta"] or row["target"] != target_json(row["meta"])):
                raise ValueError(f"Expected an original image-quad sample at {path}:{line_no}")
            rows.append(row)
            if max_samples and len(rows) == max_samples:
                break
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def make_stratified_subset(rows, n_samples, rng):
    if n_samples == 0:
        return []
    if n_samples >= len(rows):
        return list(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["meta"]["family"]].append(row)
    floor = max(1, min(25, n_samples // len(groups)))
    chosen, extras, remaining = [], [], []
    for family in sorted(groups):
        pool = groups[family]
        rng.shuffle(pool)
        target = max(floor, round(len(pool) * n_samples / len(rows)))
        chosen.extend(pool[:floor])
        extras.extend(pool[floor:target])
        remaining.extend(pool[target:])
    rng.shuffle(extras)
    chosen.extend(extras[:max(0, n_samples - len(chosen))])
    if len(chosen) < n_samples:
        chosen.extend(rng.sample(remaining, n_samples - len(chosen)))
    rng.shuffle(chosen)
    return chosen[:n_samples]


def unpack_shards(shards, work_dir: Path, fingerprint: str, workers: int = 8):
    unpacked_marker = work_dir / ".unpacked_ok"
    if unpacked_marker.is_file() and unpacked_marker.read_text(encoding="utf8").strip() == fingerprint:
        print(f"Local scratch already unpacked ({len(shards)} shards, fp={fingerprint[:12]}), reusing.", flush=True)
        return
    # Clear any stale unpacked shards and marker before re-extracting so removed shards never leak into manifests.
    if unpacked_marker.exists():
        unpacked_marker.unlink()
    shutil.rmtree(work_dir / "cloud_views", ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    # Pre-create shared parent dirs so concurrent tarfile.extractall threads never race on os.makedirs.
    for split in ("train", "test"):
        (work_dir / "cloud_views" / split).mkdir(parents=True, exist_ok=True)

    def _verify_and_extract(item):
        tar_path, expected_sha = item
        actual_sha = sha256_file(tar_path)
        if actual_sha != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch for {tar_path}: expected {expected_sha}, got {actual_sha}")
        with tarfile.open(tar_path, "r") as tf:
            try:
                tf.extractall(path=work_dir, filter="data")
            except TypeError:
                tf.extractall(path=work_dir)
        return tar_path.name

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_verify_and_extract, shards))
    unpacked_marker.write_text(fingerprint + "\n", encoding="utf8")
    print(f"Verified & unpacked {len(shards)} shards -> {work_dir} in {time.monotonic() - t0:.1f}s", flush=True)


def _validate_manifest_file(path: Path, data_root: Path):
    if not path.is_file():
        return None
    count = 0
    with path.open("r", encoding="utf8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if not (data_root / row["image"]).is_file():
                return None
            count += 1
    return count


def build_manifests(
    data_roots,
    image_root: Path,
    out_dir: Path,
    *,
    test_only_from_first: bool = False,
    strict_recipes: bool = False,
):
    if isinstance(data_roots, Path):
        data_roots = [data_roots]
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    hashes = {}
    recipes_by_split = {"train": set(), "test": set()}
    for split in ("train", "test"):
        roots_for_split = [data_roots[0]] if (split == "test" and test_only_from_first) else list(data_roots)
        samples = []
        n_shards = 0
        for root_dir in roots_for_split:
            split_root = root_dir / "cloud_views" / split
            truth_files = sorted(split_root.glob("*/truth.jsonl")) if split_root.is_dir() else []
            if not truth_files and (root_dir / "truth.jsonl").is_file() and split == "train":
                truth_files = [root_dir / "truth.jsonl"]
            n_shards += len(truth_files)
            for tf in truth_files:
                shard_dir = tf.parent
                for line in tf.read_text(encoding="utf8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    rec = _recipe_tuple(row)
                    if rec is None:
                        if strict_recipes:
                            raise RuntimeError(f"Missing recipe keys in {tf}: need {RECIPE_KEYS}")
                    else:
                        recipes_by_split[split].add(rec)
                    samples.append(build_sample(row, shard_dir, image_root))
        manifest = out_dir / f"{split}_qwen.jsonl"
        payload = "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in samples).encode("utf8")
        manifest.write_bytes(payload)
        counts[split] = len(samples)
        hashes[split] = hashlib.sha256(payload).hexdigest()
        print(f"Built local {manifest}: {len(samples)} samples ({n_shards} shards)", flush=True)
        if samples:
            outside = sum(
                any(not 0 <= x <= limit for pt in s["meta"]["socket_quad_px"]
                    for x, limit in zip(pt, s["meta"]["resolution"]))
                for s in samples
            )
            print(f"{split}: {outside} off-image quads retained. First target: {samples[0]['target']}", flush=True)

    # Strict recipe-disjointness assertion across raw truth.jsonl (skipped only for single-recipe fixed-scene mode).
    tr_rec, te_rec = recipes_by_split["train"], recipes_by_split["test"]
    if (strict_recipes or len(tr_rec) > 1) and len(te_rec) > 0:
        overlap = tr_rec & te_rec
        if overlap:
            raise RuntimeError(f"RECIPE LEAKAGE DETECTED between train and test: {len(overlap)} shared recipes! e.g. {next(iter(overlap))}")
        print(f"Verified recipe disjointness: train_recipes={len(tr_rec)}, test_recipes={len(te_rec)}, overlap=0", flush=True)
    return counts, hashes


def try_load_cached_manifests(manifest_dir: Path, work_dir: Path, data_root: Path, fingerprint: str,
                              min_train: int, min_test: int):
    ready_path = manifest_dir / "READY"
    if not ready_path.is_file():
        return None
    try:
        meta = json.loads(ready_path.read_text(encoding="utf8"))
    except json.JSONDecodeError as exc:
        print(f"Rebuilding invalid cache {ready_path}: {exc}", flush=True)
        return None
    if meta.get("fingerprint") != fingerprint or meta.get("schema") != SCHEMA_VERSION:
        return None
    counts = meta.get("counts", {})
    hashes = meta.get("hashes", {})
    if counts.get("train", 0) < min_train or counts.get("test", 0) < min_test:
        return None
    work_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        src = manifest_dir / f"{split}_qwen.jsonl"
        if not src.is_file():
            return None
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes.get(split):
            return None
        dst = work_dir / f"{split}_qwen.jsonl"
        dst.write_bytes(data)
        verified_n = _validate_manifest_file(dst, data_root)
        if verified_n != counts[split]:
            return None
    return counts


def publish_manifests(work_dir: Path, manifest_dir: Path, fingerprint: str, counts: dict, hashes: dict,
                      sources: list[str]):
    manifest_dir.mkdir(parents=True, exist_ok=True)
    if manifest_dir != work_dir:
        for split in ("train", "test"):
            src = work_dir / f"{split}_qwen.jsonl"
            dst = manifest_dir / f"{split}_qwen.jsonl"
            dst.write_bytes(src.read_bytes())
    ready_meta = {
        "schema": SCHEMA_VERSION,
        "sources": sources,
        "fingerprint": fingerprint,
        "counts": counts,
        "hashes": hashes,
    }
    # Write READY strictly after manifests are validated and flushed.
    (manifest_dir / "READY").write_text(json.dumps(ready_meta, indent=2) + "\n", encoding="utf8")
    print(f"Published validated {SCHEMA_VERSION} manifests to {manifest_dir} (fp={fingerprint[:12]})", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tar-dir", type=Path, required=True, help="Primary directory with *.tar and *.tar.sha256 shards (or unpacked cloud_views/)")
    p.add_argument("--extra-tar-dir", type=Path, action="append", default=[], help="Optional additional shard directories to merge into train (and test unless --test-only-from-first)")
    p.add_argument("--test-only-from-first", action="store_true", help="Take test split exclusively from --tar-dir (keeps extra parts' test shards frozen)")
    p.add_argument("--work-dir", type=Path, required=True, help="Fast local scratch directory to unpack shards and stage local manifests")
    p.add_argument("--manifest-dir", type=Path, default=None, help="Persistent directory (e.g. on Azure Storage) to cache *_qwen.jsonl after first creation")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--min-train", type=int, default=1)
    p.add_argument("--min-test", type=int, default=0)
    args = p.parse_args()

    work_dir = args.work_dir.resolve()
    manifest_dir = (args.manifest_dir or work_dir).resolve()
    source_dirs = [args.tar_dir.resolve()] + [d.resolve() for d in args.extra_tar_dir]

    if len(source_dirs) == 1 and not args.test_only_from_first:
        tar_dir = source_dirs[0]
        shards = _collect_tar_shards(tar_dir)
        if shards:
            fingerprint = _dataset_fingerprint(shards)
            unpack_shards(shards, work_dir, fingerprint, workers=args.workers)
            data_roots = [work_dir]
            img_root = work_dir
        else:
            truth_files = sorted(tar_dir.rglob("truth.jsonl"))
            if not truth_files:
                raise RuntimeError(f"No completed .tar+.tar.sha256 shards or truth.jsonl found in {tar_dir}")
            h = hashlib.sha256()
            for tf in truth_files:
                h.update(f"{tf.relative_to(tar_dir).as_posix()}:{sha256_file(tf)}\n".encode("utf8"))
            fingerprint = h.hexdigest()
            data_roots = [tar_dir]
            img_root = tar_dir
    else:
        # Multi-source merge: unpack each source into an isolated part_<i> namespace under work_dir.
        h = hashlib.sha256(f"multi:test_first={args.test_only_from_first}".encode("utf8"))
        data_roots = []
        for idx, src_dir in enumerate(source_dirs):
            part_dir = work_dir / f"part_{idx}"
            shards = _collect_tar_shards(src_dir)
            if not shards:
                raise RuntimeError(f"No completed .tar+.tar.sha256 shards found in {src_dir}")
            if idx > 0 and args.test_only_from_first:
                # Skip unpacking frozen test shards from extra parts to save scratch disk & time.
                shards = [(p, sha) for p, sha in shards if not p.name.startswith("test_")]
            part_fp = _dataset_fingerprint(shards, extra_tag=f"part_{idx}")
            unpack_shards(shards, part_dir, part_fp, workers=args.workers)
            h.update(f"part_{idx}:{part_fp}\n".encode("utf8"))
            data_roots.append(part_dir)
        fingerprint = h.hexdigest()
        img_root = work_dir

    # The unpacked images are shared; only the manifest depends on the opening definition.
    spec = json.dumps([fingerprint, SCHEMA_VERSION, SYSTEM_PROMPT, IMAGE_QUAD_PROMPT, OPENING_SIDE_MM], sort_keys=True)
    fingerprint = hashlib.sha256(spec.encode("utf8")).hexdigest()

    # Reuse persistent manifests only when fingerprint, hashes, counts, and image paths all validate.
    cached_counts = try_load_cached_manifests(
        manifest_dir, work_dir, img_root, fingerprint, args.min_train, args.min_test
    )
    if cached_counts is not None:
        print(
            f"Reusing validated {SCHEMA_VERSION} manifests from {manifest_dir} (fp={fingerprint[:12]}): "
            f"train={cached_counts['train']}, test={cached_counts['test']}",
            flush=True,
        )
        return

    # Build locally in writable work_dir (never mutating read-only unpacked source dirs).
    counts, hashes = build_manifests(
        data_roots,
        image_root=img_root,
        out_dir=work_dir,
        test_only_from_first=args.test_only_from_first,
        strict_recipes=(len(source_dirs) > 1 or args.test_only_from_first),
    )
    if counts["train"] < args.min_train or counts["test"] < args.min_test:
        raise RuntimeError(
            f"Insufficient samples: got train={counts['train']}, test={counts['test']} "
            f"(expected >= {args.min_train} train, >= {args.min_test} test). Persistent cache NOT updated."
        )
    publish_manifests(
        work_dir,
        manifest_dir,
        fingerprint,
        counts,
        hashes,
        sources=[str(d) for d in source_dirs],
    )


if __name__ == "__main__":
    main()
