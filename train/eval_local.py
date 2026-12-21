"""Local detailed evaluation & failure visualization for Qwen3.5-9B B1 LoRA checkpoints on 1 or 2 GPUs."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import time

from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from train_qwen35 import (
    EvalCollator,
    InsertionDataset,
    load_jsonl,
    parse_b1_prediction,
    resolve_eos_ids,
    set_use_cache,
)

PIXEL_BIN_LABELS = ["0-5px", "5-10px", "10-20px", "20-40px", "40-80px", "80-120px"]
ANGLE_BIN_LABELS = ["0-2deg", "2-5deg", "5-10deg", "10-20deg", "20-45deg"]


def _stats(vals):
    if not vals:
        return {"mean": None, "median": None, "p90": None, "p95": None, "max": None}
    s = sorted(vals)
    n = len(s)
    return {
        "mean": round(sum(s) / n, 3),
        "median": round(statistics.median(s), 3),
        "p90": round(s[min(n - 1, int(0.90 * n))], 3),
        "p95": round(s[min(n - 1, int(0.95 * n))], 3),
        "max": round(s[-1], 3),
    }


def _group_metrics(records):
    n = len(records)
    if n == 0:
        return {"count": 0}
    valid = [r for r in records if r["valid"]]
    pass_10_5 = sum(1 for r in valid if r["delta_err_px"] <= 10.0 and r["yaw_err_deg"] <= 5.0)
    pass_5_3 = sum(1 for r in valid if r["delta_err_px"] <= 5.0 and r["yaw_err_deg"] <= 3.0)
    pass_3_2 = sum(1 for r in valid if r["delta_err_px"] <= 3.0 and r["yaw_err_deg"] <= 2.0)
    return {
        "count": n,
        "json_valid_rate": round(len(valid) / n, 4),
        "pass_10px_5deg": round(pass_10_5 / n, 4),
        "pass_5px_3deg": round(pass_5_3 / n, 4),
        "pass_3px_2deg": round(pass_3_2 / n, 4),
        "plug_err_px": _stats([r["plug_err_px"] for r in valid]),
        "socket_err_px": _stats([r["socket_err_px"] for r in valid]),
        "delta_err_px": _stats([r["delta_err_px"] for r in valid]),
        "yaw_err_deg": _stats([r["yaw_err_deg"] for r in valid]),
    }


def build_detailed_report(records):
    report = {
        "overall": _group_metrics(records),
        "near_aligned_lt10px": _group_metrics([r for r in records if r["gt_delta_norm_px"] < 10.0]),
        "by_view_mode": {
            mode: _group_metrics([r for r in records if r["view_mode"] == mode])
            for mode in ("standard", "narrow")
        },
        "by_pixel_bin": {
            PIXEL_BIN_LABELS[b]: _group_metrics([r for r in records if r["pixel_bin"] == b])
            for b in range(len(PIXEL_BIN_LABELS))
        },
        "by_angle_bin": {
            ANGLE_BIN_LABELS[b]: _group_metrics([r for r in records if r["angle_bin"] == b])
            for b in range(len(ANGLE_BIN_LABELS))
        },
    }
    families = sorted({r["family"] for r in records if r.get("family")})
    if len(families) > 1:
        report["by_family"] = {
            fam: _group_metrics([r for r in records if r["family"] == fam]) for fam in families
        }

    # Failure root-cause breakdown among samples failing 10px / 5deg.
    failed = [
        r for r in records
        if (not r["valid"]) or r["delta_err_px"] > 10.0 or r["yaw_err_deg"] > 5.0
    ]
    report["failure_breakdown"] = {
        "total_failed": len(failed),
        "invalid_json": sum(1 for r in failed if not r["valid"]),
        "delta_only_gt10px": sum(1 for r in failed if r["valid"] and r["delta_err_px"] > 10.0 and r["yaw_err_deg"] <= 5.0),
        "yaw_only_gt5deg": sum(1 for r in failed if r["valid"] and r["delta_err_px"] <= 10.0 and r["yaw_err_deg"] > 5.0),
        "both_gt10px_and_5deg": sum(1 for r in failed if r["valid"] and r["delta_err_px"] > 10.0 and r["yaw_err_deg"] > 5.0),
        "plug_err_gt_socket_err_among_delta_fail": sum(
            1 for r in failed if r["valid"] and r["delta_err_px"] > 10.0 and r["plug_err_px"] > r["socket_err_px"]
        ),
        "socket_err_ge_plug_err_among_delta_fail": sum(
            1 for r in failed if r["valid"] and r["delta_err_px"] > 10.0 and r["socket_err_px"] >= r["plug_err_px"]
        ),
    }

    def _fail_key(r):
        if not r["valid"]:
            return (1, 1e9)
        return (0, max(r["delta_err_px"] / 10.0, r["yaw_err_deg"] / 5.0))

    worst = sorted(failed, key=_fail_key, reverse=True)[:15]
    report["worst_cases"] = worst
    return report


def save_failure_grid(worst, image_root: Path, out_path: Path, max_n: int = 12):
    items = worst[:max_n]
    if not items:
        return
    cols = 3
    rows = math.ceil(len(items) / cols)
    w, h = 640, 480
    canvas = Image.new("RGB", (cols * w, rows * h), (20, 20, 20))
    for idx, r in enumerate(items):
        p = Path(r["image"])
        img_path = p if p.is_absolute() else (image_root / p)
        if not img_path.is_file():
            continue
        with Image.open(img_path) as im:
            tile = im.convert("RGB")
        draw = ImageDraw.Draw(tile)
        gt_tip, gt_sock = r["gt_tip_px"], r["gt_sock_px"]
        # Green = GT (circle=plug, square=socket), Red = Pred (circle=plug, square=socket)
        draw.ellipse([gt_tip[0]-6, gt_tip[1]-6, gt_tip[0]+6, gt_tip[1]+6], outline=(0, 255, 0), width=3)
        draw.rectangle([gt_sock[0]-6, gt_sock[1]-6, gt_sock[0]+6, gt_sock[1]+6], outline=(0, 255, 0), width=3)
        draw.line([tuple(gt_tip), tuple(gt_sock)], fill=(0, 255, 0), width=2)
        if r["valid"]:
            pt, ps = r["pred_tip_px"], r["pred_sock_px"]
            draw.ellipse([pt[0]-6, pt[1]-6, pt[0]+6, pt[1]+6], outline=(255, 60, 60), width=3)
            draw.rectangle([ps[0]-6, ps[1]-6, ps[0]+6, ps[1]+6], outline=(255, 60, 60), width=3)
            draw.line([tuple(pt), tuple(ps)], fill=(255, 60, 60), width=2)
            label = (
                f"#{idx+1} {r['view_mode']} d_err={r['delta_err_px']:.1f}px "
                f"(p={r['plug_err_px']:.1f}, s={r['socket_err_px']:.1f}) "
                f"yaw_err={r['yaw_err_deg']:.1f}d (gt={r['gt_yaw_deg']:.1f})"
            )
        else:
            label = f"#{idx+1} INVALID_JSON: {r['pred_text'][:40]}"
        draw.rectangle([0, 0, w, 24], fill=(0, 0, 0))
        draw.text((6, 5), label, fill=(255, 255, 255))
        canvas.paste(tile, ((idx % cols) * w, (idx // cols) * h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved failure visualization grid ({len(items)} cases) -> {out_path}", flush=True)


def run_worker(rank: int, world_size: int, args):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    rows = load_jsonl(args.test_jsonl)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    shard = rows[rank::world_size]

    processor = AutoProcessor.from_pretrained(str(args.lora_dir))
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    eos_ids = resolve_eos_ids(processor)

    base = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, str(args.lora_dir)).merge_and_unload()
    model.eval()
    set_use_cache(model, True)
    model.to(device)

    loader = DataLoader(
        InsertionDataset(shard, args.image_root),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=EvalCollator(processor),
    )

    records = []
    t0 = time.monotonic()
    idx_cursor = 0
    with torch.no_grad():
        for inputs, metas, targets in loader:
            inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
            prompt_len = inputs["input_ids"].shape[1]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=48,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=eos_ids,
                    pad_token_id=processor.tokenizer.pad_token_id,
                )
            texts = processor.batch_decode(gen_ids[:, prompt_len:], skip_special_tokens=True)
            for text, meta, target in zip(texts, metas, targets):
                orig_row = shard[idx_cursor]
                idx_cursor += 1
                w, h = meta["resolution"]
                gt_tip, gt_sock, gt_delta = meta["tip_px"], meta["target_px"], meta["delta_px"]
                gt_yaw = float(meta["yaw_deg"])
                gt_delta_norm = math.hypot(gt_delta[0], gt_delta[1])
                parsed = parse_b1_prediction(text)
                base_rec = {
                    "image": orig_row["image"],
                    "pred_text": text,
                    "target": target,
                    "family": meta.get("family", ""),
                    "view_mode": meta["view_mode"],
                    "pixel_bin": meta.get("pixel_bin", -1),
                    "angle_bin": meta.get("angle_bin", -1),
                    "gt_tip_px": gt_tip,
                    "gt_sock_px": gt_sock,
                    "gt_delta_norm_px": round(gt_delta_norm, 3),
                    "gt_yaw_deg": round(gt_yaw, 3),
                }
                if parsed is None:
                    base_rec["valid"] = False
                    records.append(base_rec)
                    continue
                pred_plug_1k, pred_sock_1k, pred_yaw = parsed
                pred_tip = [pred_plug_1k[0] / 1000.0 * w, pred_plug_1k[1] / 1000.0 * h]
                pred_sock = [pred_sock_1k[0] / 1000.0 * w, pred_sock_1k[1] / 1000.0 * h]
                pred_delta = [pred_sock[0] - pred_tip[0], pred_sock[1] - pred_tip[1]]
                yaw_diff = abs(pred_yaw - gt_yaw)
                if meta.get("family") == "Hex":
                    yaw_diff = abs((pred_yaw - gt_yaw + 30.0) % 60.0 - 30.0)
                base_rec.update({
                    "valid": True,
                    "pred_tip_px": [round(x, 2) for x in pred_tip],
                    "pred_sock_px": [round(x, 2) for x in pred_sock],
                    "plug_err_px": round(math.hypot(pred_tip[0] - gt_tip[0], pred_tip[1] - gt_tip[1]), 3),
                    "socket_err_px": round(math.hypot(pred_sock[0] - gt_sock[0], pred_sock[1] - gt_sock[1]), 3),
                    "delta_err_px": round(math.hypot(pred_delta[0] - gt_delta[0], pred_delta[1] - gt_delta[1]), 3),
                    "yaw_err_deg": round(yaw_diff, 3),
                })
                records.append(base_rec)

    # Also measure single-frame (batch=1) inference latency on rank 0.
    latency_ms = None
    if rank == 0 and len(shard) >= 20:
        single_loader = DataLoader(
            InsertionDataset(shard[:20], args.image_root),
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=EvalCollator(processor),
        )
        latencies = []
        with torch.no_grad():
            for idx, (inputs, _, _) in enumerate(single_loader):
                inputs = {k: v.to(device) for k, v in inputs.items()}
                torch.cuda.synchronize(device)
                ts = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    model.generate(
                        **inputs,
                        max_new_tokens=48,
                        do_sample=False,
                        use_cache=True,
                        eos_token_id=eos_ids,
                        pad_token_id=processor.tokenizer.pad_token_id,
                    )
                torch.cuda.synchronize(device)
                if idx >= 3:  # skip warmup
                    latencies.append((time.perf_counter() - ts) * 1000.0)
        latency_ms = round(statistics.median(latencies), 1)

    part_path = args.out_dir / f"part_rank{rank}.json"
    part_path.write_text(json.dumps({"records": records, "elapsed_sec": round(time.monotonic() - t0, 2), "bs1_median_ms": latency_ms}), encoding="utf8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    p.add_argument("--lora-dir", type=Path, required=True)
    p.add_argument("--test-jsonl", type=Path, required=True)
    p.add_argument("--image-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--gpus", type=int, default=0, help="0 = all available GPUs")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    world_size = args.gpus or torch.cuda.device_count()
    if world_size <= 1:
        run_worker(0, 1, args)
    else:
        torch.multiprocessing.spawn(run_worker, args=(world_size, args), nprocs=world_size, join=True)

    all_records = []
    bs1_ms = None
    max_sec = 0.0
    for r in range(world_size):
        p_file = args.out_dir / f"part_rank{r}.json"
        data = json.loads(p_file.read_text(encoding="utf8"))
        all_records.extend(data["records"])
        max_sec = max(max_sec, data["elapsed_sec"])
        if data["bs1_median_ms"] is not None:
            bs1_ms = data["bs1_median_ms"]
        p_file.unlink()

    report = build_detailed_report(all_records)
    report["runtime"] = {
        "gpus": world_size,
        "batch_size_per_gpu": args.batch_size,
        "total_eval_sec": round(max_sec, 1),
        "single_frame_bs1_median_ms": bs1_ms,
    }
    (args.out_dir / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    (args.out_dir / "eval_predictions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_records), encoding="utf8"
    )
    save_failure_grid(report["worst_cases"], args.image_root, args.out_dir / "failure_cases.png")
    print(json.dumps(report["overall"], indent=2), flush=True)
    print("Failure breakdown:", json.dumps(report["failure_breakdown"]), flush=True)
    print("Runtime:", json.dumps(report["runtime"]), flush=True)


if __name__ == "__main__":
    main()
