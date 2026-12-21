#!/usr/bin/env python3
"""Download third-party gripper meshes (MuJoCo Menagerie) and HDRI/PBR textures (Poly Haven)
from hands/manifest.json and lighting/manifest.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import urllib.request

ASSETS_DIR = Path(__file__).resolve().parent
UA = "PlugAlignAssetFetcher/1.0"


def _hash_file(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_entries(only: str = "all") -> tuple[list[dict], dict[str, int]]:
    entries: list[dict] = []
    group_counts: dict[str, int] = {}

    if only in ("all", "hands"):
        hands_manifest = ASSETS_DIR / "hands/manifest.json"
        if not hands_manifest.is_file():
            raise FileNotFoundError(f"Required asset manifest missing: {hands_manifest}")
        items = json.loads(hands_manifest.read_text(encoding="utf8"))
        group_counts["hands"] = len(items)
        for item in items:
            rel = item["file"].replace("\\", "/")
            entries.append({
                "dst": ASSETS_DIR / "hands" / rel,
                "cache_rel": f"hands/{rel}",
                "url": item["url"],
                "algo": "sha256" if item.get("sha256") else None,
                "digest": item.get("sha256"),
            })

    if only in ("all", "lighting"):
        light_manifest = ASSETS_DIR / "lighting/manifest.json"
        if not light_manifest.is_file():
            raise FileNotFoundError(f"Required asset manifest missing: {light_manifest}")
        data = json.loads(light_manifest.read_text(encoding="utf8"))
        l_count = 0
        for group in data.values():
            for item in group.values():
                fname = Path(item["file"].replace("\\", "/")).name
                entries.append({
                    "dst": ASSETS_DIR / "lighting" / fname,
                    "cache_rel": f"lighting/{fname}",
                    "url": item["url"],
                    "algo": "md5" if item.get("md5") else None,
                    "digest": item.get("md5"),
                })
                l_count += 1
        group_counts["lighting"] = l_count

    return entries, group_counts


def _is_valid(path: Path, algo: str | None, digest: str | None, verify: bool) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if verify and algo and digest:
        return _hash_file(path, algo) == digest
    return True


def _fetch_one(entry: dict, cache_dir: Path | None, verify: bool, check_only: bool) -> tuple[str, str]:
    dst: Path = entry["dst"]
    algo, digest = entry["algo"], entry["digest"]
    rel = entry["cache_rel"]

    if _is_valid(dst, algo, digest, verify):
        return ("ok", rel)
    if check_only:
        return ("missing", rel)

    dst.parent.mkdir(parents=True, exist_ok=True)
    cache_path = (cache_dir / rel) if cache_dir is not None else None

    if cache_path is not None and _is_valid(cache_path, algo, digest, verify):
        shutil.copy2(cache_path, dst)
        return ("cached", rel)

    last_err = None
    for attempt in range(1, 4):
        tmp = dst.with_suffix(dst.suffix + ".part")
        try:
            req = urllib.request.Request(entry["url"], headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=45) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            if verify and algo and digest:
                got = _hash_file(tmp, algo)
                if got != digest:
                    raise ValueError(f"{algo} mismatch for {rel}: expected {digest}, got {got}")
            tmp.replace(dst)
            if cache_path is not None:
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    ctmp = cache_path.with_suffix(cache_path.suffix + ".part")
                    shutil.copy2(dst, ctmp)
                    ctmp.replace(cache_path)
                except OSError:
                    pass
            return ("downloaded", rel)
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink()
            if attempt < 3:
                time.sleep(1.5 * attempt)

    raise RuntimeError(f"Failed to download {rel} from {entry['url']}: {last_err}")


def main() -> int:
    p = argparse.ArgumentParser(description="Fetch third-party hand meshes and HDRI/PBR lighting assets.")
    p.add_argument("--cache-dir", type=Path, default=None, help="Optional shared cache directory (e.g. cloud /mnt/exp/.../.cache/assets)")
    p.add_argument("--only", choices=("all", "hands", "lighting"), default="all", help="Restrict fetch/check to one asset group")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--check", action="store_true", help="Only verify local presence/integrity without downloading")
    p.add_argument("--no-verify", action="store_true", help="Skip sha256/md5 verification (check non-empty only)")
    args = p.parse_args()

    verify = not args.no_verify
    entries, group_counts = _collect_entries(only=args.only)
    if not entries:
        print("No manifest entries found.", file=sys.stderr)
        return 1

    cache_dir = args.cache_dir.resolve() if args.cache_dir else None
    t0 = time.monotonic()
    counts = {"ok": 0, "cached": 0, "downloaded": 0, "missing": 0}
    missing_list: list[str] = []

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_fetch_one, e, cache_dir, verify, args.check) for e in entries]
        for fut in futs:
            status, rel = fut.result()
            counts[status] += 1
            if status == "missing":
                missing_list.append(rel)

    dt = time.monotonic() - t0
    grp_str = ", ".join(f"{k}={v}" for k, v in group_counts.items())
    print(
        f"Assets ({len(entries)} total: {grp_str}; verify={'on' if verify else 'off'}): "
        f"ok={counts['ok']} cached={counts['cached']} downloaded={counts['downloaded']} "
        f"missing={counts['missing']} ({dt:.2f}s)",
        flush=True,
    )
    if missing_list:
        for m in missing_list[:10]:
            print(f"  MISSING: {m}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
