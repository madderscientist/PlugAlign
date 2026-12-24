"""Linux/AMLT production renderer with persistent GPU workers and async batched upload."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import queue
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from direction import verify_mixed_row


class _HashingWriter:
    def __init__(self, fp):
        self._fp = fp
        self.sha = hashlib.sha256()
        self.size = 0

    def write(self, data):
        self.sha.update(data)
        self.size += len(data)
        return self._fp.write(data)

    def flush(self):
        return self._fp.flush()


def hardware():
    cpus = len(os.sched_getaffinity(0))
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.exists():
        limit, period = quota.read_text().split()
        if limit != "max":
            cpus = min(cpus, max(1, int(limit) // int(period)))
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    gpus = [tuple(part.strip() for part in line.split(",")) for line in info.strip().splitlines() if line.strip()]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        ids = [v.strip() for v in visible.split(",") if v.strip()]
        cards = []
        for token in ids:
            if token == "-1":
                raise RuntimeError("No GPU allocated")
            match = next((g for g in gpus if g[0] == token or g[1].startswith(token)), None)
            mem = int(match[2]) if match else 8192
            cards.append((token, mem))
    else:
        cards = [(idx, int(mem)) for idx, _, mem in gpus]
    if not cards:
        raise RuntimeError("No GPU allocated")
    return cpus, cards


def default_scratch():
    scratch = Path("/scratch")
    if scratch.is_dir() and os.access(scratch, os.W_OK):
        return scratch / "insert-work"
    return Path(tempfile.gettempdir()) / "insert-work"


def finalize_shard(folder, start, count):
    rows = []
    for i in range(start, start + count):
        meta_path = folder / "metadata" / f"row_{i}.json"
        r = json.loads(meta_path.read_text())
        verify_mixed_row(r, i)
        img_path = folder / r["image"]
        if not img_path.is_file() or img_path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty rendered image: {img_path}")
        rows.append(r)
    (folder / "truth.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    coverage = {
        k: Counter(r[k] for r in rows)
        for k in ("plug", "carrier", "gripper", "view_mode", "pixel_bin", "angle_bin")
    }
    (folder / "audit.json").write_text(json.dumps(coverage, indent=2))


def publish_shard(work_dir, folder, dest, name, start, count, retries=3):
    t0 = time.monotonic()
    finalize_shard(folder, start, count)
    tar_name = f"{name}.tar"
    target_tar = dest / tar_name
    target_sha = dest / f"{tar_name}.sha256"
    arcname = folder.relative_to(work_dir).as_posix()
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            # Single-pass streaming tar directly to destination mount while computing SHA-256.
            with target_tar.open("wb", buffering=4 * 1024 * 1024) as raw:
                hw = _HashingWriter(raw)
                with tarfile.open(fileobj=hw, mode="w|", bufsize=4 * 1024 * 1024) as tar:
                    tar.add(folder, arcname=arcname)
                hw.flush()
            if target_tar.stat().st_size != hw.size:
                raise OSError(f"Uploaded tar size mismatch for {tar_name}")
            # Completion marker written strictly after tar is closed and flushed.
            target_sha.write_text(f"{hw.sha.hexdigest()}  {tar_name}\n")
            dt = time.monotonic() - t0
            mb = hw.size / (1024 * 1024)
            print(f"PUBLISHED {tar_name} frames={count} size={mb:.1f}MB upload={dt:.2f}s", flush=True)
            return
        except OSError as exc:
            last_err = exc
            if attempt < retries:
                print(f"Upload retry {attempt}/{retries} for {tar_name}: {exc}", flush=True)
                time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to publish {tar_name} after {retries} attempts: {last_err}") from last_err


def warmup_gpu_cache(gpu, out_root):
    """Avoid N-way PTX JIT stampede when Blender lacks a precompiled cubin for the GPU arch (e.g. A100 sm_80)."""
    blender_exe = Path(os.environ.get("BLENDER_EXE", "blender"))
    try:
        cap = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0].strip().replace(".", "")
    except Exception:
        return
    sm = f"sm_{cap}"
    cycles_lib = blender_exe.parent / "5.3/scripts/addons_core/cycles/lib"
    if not cycles_lib.is_dir() or (cycles_lib / f"kernel_{sm}.cubin.zst").is_file():
        return
    nv_cache = Path(os.environ.get("CUDA_CACHE_PATH", Path.home() / ".nv/ComputeCache"))
    optix_cache = Path(os.environ.get("OPTIX_CACHE_PATH", f"/var/tmp/OptixCache_{os.environ.get('USER', 'user')}"))
    nv_cache.mkdir(parents=True, exist_ok=True)
    optix_cache.mkdir(parents=True, exist_ok=True)
    cache_tar = out_root / ".cache" / f"cycles_jit_{sm}.tar"
    if cache_tar.is_file() and cache_tar.stat().st_size > 0:
        t0 = time.monotonic()
        with tarfile.open(cache_tar, "r") as tar:
            for member in tar.getmembers():
                if member.name.startswith("nv-cache/"):
                    rel = member.name[len("nv-cache/"):]
                    if rel:
                        dest_p = nv_cache / rel
                        if member.isdir():
                            dest_p.mkdir(parents=True, exist_ok=True)
                        else:
                            dest_p.parent.mkdir(parents=True, exist_ok=True)
                            with tar.extractfile(member) as src, dest_p.open("wb") as dst:
                                shutil.copyfileobj(src, dst)
                elif member.name.startswith("optix-cache/"):
                    rel = member.name[len("optix-cache/"):]
                    if rel:
                        dest_p = optix_cache / rel
                        if member.isdir():
                            dest_p.mkdir(parents=True, exist_ok=True)
                        else:
                            dest_p.parent.mkdir(parents=True, exist_ok=True)
                            with tar.extractfile(member) as src, dest_p.open("wb") as dst:
                                shutil.copyfileobj(src, dst)
        print(f"Loaded pre-warmed Cycles {sm} cache from {cache_tar} in {time.monotonic() - t0:.2f}s", flush=True)
        return
    print(f"No precompiled Cycles kernel_{sm}.cubin.zst; warming up JIT cache once on GPU {gpu}...", flush=True)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="cycles-warmup-") as td:
        cmd = [
            str(blender_exe), "-b", "-t", "4", "--python-exit-code", "1",
            "-P", "src/devices.py", "--", "--mixed", "--optix", "--fixed-scene",
            "--split", "train", "--start", "300000", "--count", "1",
            "--samples", "12", "--views-per-scene", "1", "--out", td,
        ]
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(gpu),
            OMP_NUM_THREADS="4",
            CUDA_CACHE_PATH=str(nv_cache),
            OPTIX_CACHE_PATH=str(optix_cache),
        )
        subprocess.run(cmd, check=True, cwd=ROOT, env=env)
    print(f"Cycles {sm} JIT warmup complete in {time.monotonic() - t0:.1f}s; caching to {cache_tar}", flush=True)
    try:
        cache_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(cache_tar, "w") as tar:
            tar.add(nv_cache, arcname="nv-cache")
            tar.add(optix_cache, arcname="optix-cache")
    except OSError as exc:
        print(f"Warning: could not persist {cache_tar}: {exc}", flush=True)


class BlenderWorker:
    def __init__(self, gpu, threads, samples, views_per_scene, worker_id, fixed_scene=False, scene_seed=489, optix_cache_dir=None):
        self.gpu = gpu
        self.worker_id = worker_id
        cmd = [
            os.environ.get("BLENDER_EXE", "blender"),
            "-b",
            "-t",
            str(threads),
            "--python-exit-code",
            "1",
            "-P",
            "src/devices.py",
            "--",
            "--mixed",
            "--optix",
            "--worker-stdin",
            "--samples",
            str(samples),
            "--views-per-scene",
            str(views_per_scene),
        ]
        if fixed_scene:
            cmd.extend(["--fixed-scene", "--scene-seed", str(scene_seed)])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS=str(threads))
        if optix_cache_dir is not None:
            env["OPTIX_CACHE_PATH"] = str(optix_cache_dir)
        self.proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._task_seq = 0
        self._wait_for("@@READY")

    def _wait_for(self, marker):
        tail = []
        for line in self.proc.stdout:
            s = line.rstrip()
            if s == marker:
                return
            if s.startswith(("CYCLES ", "RETRY ")):
                print(f"[GPU {self.gpu} W{self.worker_id}] {s}", flush=True)
            if s:
                tail.append(s)
                if len(tail) > 30:
                    tail.pop(0)
        rc = self.proc.wait()
        raise RuntimeError(
            f"Blender worker GPU {self.gpu} W{self.worker_id} exited ({rc}) waiting for {marker}:\n"
            + "\n".join(tail)
        )

    def run_task(self, folder, split, start, count, job_seed, views_per_scene):
        self._task_seq += 1
        tid = self._task_seq
        payload = {
            "id": tid,
            "out": str(folder),
            "split": split,
            "start": start,
            "count": count,
            "job_seed": job_seed,
            "views_per_scene": views_per_scene,
        }
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        self._wait_for(f"@@DONE {tid}")

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.kill()
                self.proc.wait()


def render_shard_with_pool(workers, folder, split, start, count, job_seed, views_per_scene, stop_event, step=None):
    step = max(1, step or views_per_scene)
    chunks = queue.Queue()
    for i in range(start, start + count, step):
        chunks.put((i, min(step, start + count - i)))

    errors = []
    err_lock = threading.Lock()

    def run_worker(w):
        while not stop_event.is_set():
            try:
                c_start, c_count = chunks.get_nowait()
            except queue.Empty:
                return
            try:
                w.run_task(folder, split, c_start, c_count, job_seed, views_per_scene)
            except Exception as exc:
                with err_lock:
                    errors.append(exc)
                stop_event.set()
                return

    threads = [threading.Thread(target=run_worker, args=(w,), daemon=True) for w in workers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("group", type=int, help="first group; each contains 10 train shards and 1 test shard")
    p.add_argument("--groups", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--fixed-scene", action="store_true", help="Fixed plug, carrier, gripper, and lighting; vary camera and pose only")
    p.add_argument("--scene-seed", type=int, default=489, help="Fixed scene lighting/material seed")
    p.add_argument("--train-frames", type=int, default=0, help="Number of training frames for this job")
    p.add_argument("--test-frames", type=int, default=0, help="Number of test frames for this job")
    p.add_argument("--train-shard-start", type=int, default=0,
                   help="First shard ID for --train-frames; test shards still start at zero")
    p.add_argument("--shard-size", type=int, default=300, help="Frames per shard when using --train-frames/--test-frames")
    p.add_argument("--workers", type=int, default=0, help="persistent Blender workers per GPU; 0 = auto")
    p.add_argument("--views-per-scene", type=int, default=15, help="views rendered per built scene")
    p.add_argument("--samples", type=int, default=12, help="Cycles samples per pixel")
    p.add_argument("--upload-workers", type=int, default=0, help="async uploader threads; 0 = auto")
    p.add_argument("--upload-queue", type=int, default=0, help="max completed shards buffered before backpressure")
    p.add_argument("--scratch", type=Path, default=None, help="local fast staging directory")
    p.add_argument("--subdir", type=str, default="", help="override destination subdir under --out (default: smoke/fixed_scene/mixed)")
    p.add_argument(
        "--out",
        type=Path,
        default=os.environ.get("OUTPUT_DIR") or os.environ.get("AMLT_OUTPUT_DIR"),
    )
    args = p.parse_args()

    if not args.out or not 0 <= args.group < args.group + args.groups <= 1000 or not 0 <= args.workers <= 8:
        p.error("Set --out / OUTPUT_DIR / AMLT_OUTPUT_DIR; group range 0..999; workers 0..8")
    if args.views_per_scene < 1 or args.shard_size < 1:
        p.error("--views-per-scene and --shard-size must be >= 1")
    if args.train_shard_start < 0 or (args.train_shard_start and (args.smoke or args.train_frames <= 0)):
        p.error("--train-shard-start must be nonnegative and requires --train-frames outside smoke mode")

    job_seed = secrets.token_hex(16)
    os.environ["INSERT_JOB_SEED"] = job_seed
    print("Random job seed:", job_seed, flush=True)

    out_root = args.out.resolve()
    subdir = args.subdir.strip() or ("smoke" if args.smoke else ("fixed_scene" if args.fixed_scene else "mixed"))
    dest = out_root if out_root.name == subdir else out_root / subdir
    dest.mkdir(parents=True, exist_ok=True)

    cpus, cards = hardware()
    if args.smoke:
        cards = cards[:1]
    cpu_share = max(1, cpus // len(cards))
    views_per_scene = 1 if args.smoke else args.views_per_scene

    # Build (split, shard_id, frame_count) task list.
    if args.smoke:
        tasks = [("train", args.group * 10, 5)]
    elif args.train_frames > 0 or args.test_frames > 0:
        tasks = []
        for split, total_n in (("test", args.test_frames), ("train", args.train_frames)):
            shard_id = args.train_shard_start if split == "train" else 0
            rem = total_n
            while rem > 0:
                n = min(args.shard_size, rem)
                tasks.append((split, shard_id, n))
                shard_id += 1
                rem -= n
    else:
        tasks = [
            (split, shard, 300)
            for g in range(args.group, args.group + args.groups)
            for split, shard in ([("test", g)] + [("train", 10 * g + i) for i in range(10)])
        ]

    pending = []
    skipped = 0
    for split, shard, shard_count in tasks:
        name = f"{split}_{shard:04}"
        if (dest / f"{name}.tar.sha256").is_file() and (dest / f"{name}.tar").is_file():
            skipped += 1
        else:
            pending.append((split, shard, shard_count))

    total_frames = sum(c for _, _, c in pending)
    mode_str = f"fixed_scene(seed={args.scene_seed})" if args.fixed_scene else f"views/scene={views_per_scene}"
    print(
        f"CPUs={cpus} GPUs={len(cards)} mode={mode_str} "
        f"shards={len(pending)} frames={total_frames} (skipped={skipped}) dest={dest}",
        flush=True,
    )
    if not pending:
        print("All requested shards are already published.", flush=True)
        return

    if not args.smoke:
        warmup_gpu_cache(cards[0][0], out_root)

    scratch_base = (args.scratch or default_scratch()).resolve()
    scratch_base.mkdir(parents=True, exist_ok=True)
    run_scratch = Path(tempfile.mkdtemp(prefix=f"run-{job_seed[:8]}-", dir=scratch_base))

    shard_queue = queue.Queue()
    for item in pending:
        shard_queue.put(item)

    upload_workers = args.upload_workers or min(4, max(2, len(cards)))
    upload_queue_size = args.upload_queue or max(4, len(cards))
    upload_queue = queue.Queue(maxsize=upload_queue_size)

    stop_event = threading.Event()
    err_lock = threading.Lock()
    first_error = []

    def record_error(exc):
        with err_lock:
            if not first_error:
                first_error.append(exc)
        stop_event.set()

    def uploader_loop():
        while True:
            item = upload_queue.get()
            if item is None:
                upload_queue.task_done()
                return
            work_dir, folder, name, start, shard_count = item
            try:
                if not stop_event.is_set():
                    publish_shard(work_dir, folder, dest, name, start, shard_count)
            except Exception as exc:
                record_error(exc)
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
                upload_queue.task_done()

    base_optix_cache = Path(os.environ["OPTIX_CACHE_PATH"]) if "OPTIX_CACHE_PATH" in os.environ else None

    def gpu_loop(gpu, free_mb):
        if args.smoke:
            n_workers = 1
        elif args.workers > 0:
            n_workers = args.workers
        else:
            # Persistent workers overlap CPU pose-search/PNG-encode with GPU rendering.
            n_workers = max(1, min(4, cpu_share // 2, (free_mb - 2048) // 2500))
        threads_per_worker = max(1, min(6, cpu_share // n_workers))
        print(f"GPU {gpu} free={free_mb}MB persistent_workers={n_workers} threads={threads_per_worker}", flush=True)
        pool = []
        try:
            for wid in range(n_workers):
                if stop_event.is_set():
                    return
                # Give each concurrent worker its own copy of the pre-warmed OptiX SQLite cache to avoid lock contention.
                worker_optix = None
                if base_optix_cache is not None and base_optix_cache.is_dir():
                    worker_optix = run_scratch / f"optix_g{gpu}_w{wid}"
                    shutil.copytree(base_optix_cache, worker_optix, dirs_exist_ok=True)
                pool.append(
                    BlenderWorker(
                        gpu, threads_per_worker, args.samples, views_per_scene, wid,
                        fixed_scene=args.fixed_scene, scene_seed=args.scene_seed,
                        optix_cache_dir=worker_optix,
                    )
                )

            while not stop_event.is_set():
                try:
                    split, shard, shard_count = shard_queue.get_nowait()
                except queue.Empty:
                    return
                name = f"{split}_{shard:04}"
                start = 300000 + args.shard_size * shard
                work_dir = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=run_scratch))
                folder = work_dir / "cloud_views" / split / f"{shard:04}"
                t0 = time.monotonic()
                chunk_step = 25 if args.fixed_scene else views_per_scene
                try:
                    render_shard_with_pool(
                        pool, folder, split, start, shard_count, job_seed, views_per_scene, stop_event, step=chunk_step
                    )
                except Exception as exc:
                    shutil.rmtree(work_dir, ignore_errors=True)
                    record_error(exc)
                    return
                dt = time.monotonic() - t0
                print(
                    f"RENDERED {name} gpu={gpu} frames={shard_count} time={dt:.2f}s fps={shard_count / dt:.2f}",
                    flush=True,
                )
                while not stop_event.is_set():
                    try:
                        upload_queue.put((work_dir, folder, name, start, shard_count), timeout=1.0)
                        break
                    except queue.Full:
                        continue
                else:
                    shutil.rmtree(work_dir, ignore_errors=True)
                    return
        except Exception as exc:
            record_error(exc)
        finally:
            for w in pool:
                w.close()

    t_all = time.monotonic()
    upload_threads = [threading.Thread(target=uploader_loop, daemon=True) for _ in range(upload_workers)]
    for t in upload_threads:
        t.start()

    gpu_threads = [threading.Thread(target=gpu_loop, args=(gpu, mem), daemon=True) for gpu, mem in cards]
    for t in gpu_threads:
        t.start()
    for t in gpu_threads:
        t.join()

    # Wait for all queued uploads to flush and delete local staging dirs.
    for _ in upload_threads:
        upload_queue.put(None)
    for t in upload_threads:
        t.join()

    shutil.rmtree(run_scratch, ignore_errors=True)

    if first_error:
        raise first_error[0]

    total_time = time.monotonic() - t_all
    print(
        f"DONE shards={len(pending)} frames={total_frames} wall={total_time:.2f}s "
        f"throughput={total_frames / total_time:.2f} frames/s",
        flush=True,
    )


if __name__ == "__main__":
    main()
