"""Evaluate 2B Box on GPUs or rescore saved predictions without a model."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from box_eval import build_detailed_report, merge_rank_records, prediction_record, score_batch, stats
from box_task import DEFAULT_LORA_DIR, DEFAULT_MODEL_ID, MAX_NEW_TOKENS, target_json
from prepare_qwen_dataset import load_manifest


def rescore_predictions(path: Path, max_samples: int = 0):
    records = []
    images = set()
    legacy = 0
    with path.open(encoding="utf8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            image = row["image"]
            if not image or image in images:
                raise ValueError(f"Missing or duplicate image at {path}:{line_no}: {image}")
            images.add(image)
            if "resolution" not in row:
                # The original 15k archive predates per-frame resolution metadata.
                row["resolution"] = [640, 480]
                legacy += 1
            meta = {
                "resolution": row["resolution"], "family": row["family"], "view_mode": row["view_mode"],
                "tip_px": row["gt_tip_px"], "target_px": row["gt_sock_px"],
                "socket_quad_px": row["gt_quad_px"], "yaw_deg": row["gt_yaw_deg"],
                "pixel_bin": row["pixel_bin"], "angle_bin": row["angle_bin"],
                "occupied_neighbors": row.get("occupied_neighbors"), "visible_rim": row.get("visible_rim"),
            }
            if target_json(meta) != row["target"]:
                raise ValueError(f"Image-quad target disagrees with ground truth at {path}:{line_no}")
            records.append(prediction_record(row["pred_text"], meta, row["target"], image))
            if max_samples and len(records) == max_samples:
                break
    if legacy:
        print(f"Used the original 640x480 resolution for {legacy} archived predictions.", flush=True)
    return records


def save_failure_grid(worst, image_root: Path, out_path: Path):
    from PIL import Image, ImageDraw

    items = worst[:12]
    cols = min(3, len(items))
    w, h = items[0]["resolution"]
    canvas = Image.new("RGB", (cols * w, math.ceil(len(items) / cols) * h), (20, 20, 20))
    for idx, r in enumerate(items):
        with Image.open(image_root / r["image"]) as im:
            if list(im.size) != r["resolution"]:
                raise ValueError(f"Image size differs from prediction: {r['image']}")
            tile = im.convert("RGB")
        draw = ImageDraw.Draw(tile)
        for prefix, color in (("gt", (0, 255, 0)), ("pred", (255, 60, 60))):
            if f"{prefix}_tip_px" not in r:
                continue
            x, y = r[f"{prefix}_tip_px"]
            draw.ellipse((x-6, y-6, x+6, y+6), outline=color, width=2)
            if f"{prefix}_sock_px" in r:
                x, y = r[f"{prefix}_sock_px"]
                draw.rectangle((x-6, y-6, x+6, y+6), outline=color, width=2)
                draw.polygon([tuple(p) for p in r[f"{prefix}_quad_px"]], outline=color, width=2)
        label = f"#{idx+1} {r['family']} {Path(r['image']).stem} {r['failure']}"
        if r["valid"]:
            label += (f" plug={r['plug_err_px']:.2f}px socket={r['socket_err_px']:.2f}px"
                      f" yaw={r['gt_yaw_deg']:+.2f} -> {r['pred_yaw_deg']:+d} deg")
        draw.rectangle((0, 0, tile.width, 24), fill="black")
        draw.text((6, 5), label, fill="white")
        canvas.paste(tile.resize((w, h)), ((idx % cols) * w, (idx // cols) * h))
    canvas.save(out_path)


def run_worker(rank, world_size, args, rows, parts_dir=None):
    import torch
    from torch.utils.data import DataLoader
    from qwen_inference import FrameGenerator, load_inference_model
    from train_qwen35 import EvalCollator, InsertionDataset

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    model, processor = load_inference_model(args.model_id, args.lora_dir, device)
    generator = FrameGenerator(model, processor, prefix_cache=args.prefix_cache, cuda_graph=args.cuda_graph)
    loader = DataLoader(
        InsertionDataset(rows[rank::world_size], args.image_root),
        batch_size=args.batch_size, num_workers=2, pin_memory=True, multiprocessing_context="spawn",
        collate_fn=EvalCollator(processor),
    )
    records, latencies = [], []
    for i, (inputs, samples) in enumerate(loader):
        start = time.perf_counter()
        ids = generator.generate(inputs.to(device, non_blocking=True), MAX_NEW_TOKENS)
        texts = processor.batch_decode(ids, skip_special_tokens=True)
        if args.batch_size == 1 and i >= 3:
            latencies.append((time.perf_counter() - start) * 1000)
        records.extend(score_batch(texts, samples))
    if parts_dir is None:
        return records, latencies
    (parts_dir / f"{rank}.json").write_text(json.dumps([records, latencies], allow_nan=False), encoding="utf8")


def infer(args):
    import torch

    rows = load_manifest(args.test_jsonl, args.max_samples)
    if len({r["image"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate images in {args.test_jsonl}")
    available = torch.cuda.device_count()
    if not available or args.gpus > available:
        raise RuntimeError(f"Requested {args.gpus or 'all'} CUDA devices, available: {available}")
    world_size = min(args.gpus or available, len(rows))
    if world_size == 1:
        results = [run_worker(0, 1, args, rows)]
    else:
        with TemporaryDirectory(dir=args.out_dir) as temp:
            parts_dir = Path(temp)
            torch.multiprocessing.spawn(run_worker, args=(world_size, args, rows, parts_dir), nprocs=world_size)
            results = [json.loads((parts_dir / f"{r}.json").read_bytes()) for r in range(world_size)]
    records = merge_rank_records([part for part, _ in results], rows)
    latencies = [ms for _, times in results for ms in times]
    runtime = {
        "mode": "inference", "model_id": args.model_id, "lora_dir": str(args.lora_dir) if args.lora_dir else None,
        "gpus": world_size, "batch_size_per_gpu": args.batch_size,
        "prefix_cache": args.prefix_cache, "cuda_graph": args.cuda_graph,
    }
    if latencies:
        runtime["single_frame_ms"] = stats(latencies)
    return records, runtime


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--test-jsonl", type=Path, help="Box manifest for GPU inference")
    source.add_argument("--predictions-jsonl", type=Path, help="Rescore raw responses and ground truth on CPU")
    p.add_argument("--image-root", type=Path, help="Required for inference; optional for rescoring with overlays")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-samples", type=int, default=0, help="0 = all samples")
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--lora-dir", type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--prefix-cache", action="store_true", help="Reuse the text prefix across batches")
    p.add_argument("--cuda-graph", action="store_true", help="Replay single-token decoding with --batch-size 1")
    p.add_argument("--gpus", type=int, default=0, help="0 = all available GPUs")
    args = p.parse_args(argv)
    if args.max_samples < 0 or args.gpus < 0 or args.batch_size < 1:
        p.error("Expected nonnegative --max-samples and --gpus, positive --batch-size")
    if args.cuda_graph and args.batch_size != 1:
        p.error("--cuda-graph requires --batch-size 1")
    if args.predictions_jsonl:
        if args.out_dir.resolve() == args.predictions_jsonl.resolve().parent:
            p.error("Use a separate --out-dir to preserve the original predictions and report")
    elif args.image_root is None:
        p.error("--test-jsonl requires --image-root")
    if args.model_id == DEFAULT_MODEL_ID and args.lora_dir is None:
        args.lora_dir = DEFAULT_LORA_DIR
    return args


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    if args.predictions_jsonl:
        records = rescore_predictions(args.predictions_jsonl, args.max_samples)
        runtime = {"mode": "rescore", "source": str(args.predictions_jsonl)}
    else:
        records, runtime = infer(args)
    report = build_detailed_report(records)
    runtime["total_eval_sec"] = round(time.monotonic() - start, 2)
    report["runtime"] = runtime
    (args.out_dir / "eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    with (args.out_dir / "eval_predictions.jsonl").open("w", encoding="utf8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    if args.image_root is not None and report["worst_cases"]:
        save_failure_grid(report["worst_cases"], args.image_root, args.out_dir / "failure_cases.png")
    print(json.dumps(report["overall"], indent=2), flush=True)
    print("Failure breakdown:", json.dumps(report["failure_breakdown"]), flush=True)
    print("Runtime:", json.dumps(runtime), flush=True)


if __name__ == "__main__":
    main()
