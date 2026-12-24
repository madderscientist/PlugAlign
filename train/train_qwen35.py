"""DDP LoRA training and generative Dev evaluation for the original Qwen3.5-2B Box."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import pickle
import random
import re
import time

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from peft import LoraConfig, get_peft_model, load_peft_weights, set_peft_model_state_dict
from safetensors import SafetensorError
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

from box_eval import PRIMARY_METRIC, grouped_metrics, merge_rank_records, score_batch, summarize_records
from box_task import DEFAULT_MODEL_ID, MAX_NEW_TOKENS, make_prompt_text
from prepare_qwen_dataset import load_manifest, make_stratified_subset, sha256_file
from qwen_inference import FrameGenerator, set_use_cache
from sim2real_aug import augment_sample, make_deterministic_rngs

# Vision blocks + VL merger + hybrid Gated DeltaNet / Gated Attention / FFN linear layers.
QWEN35_LORA_TARGETS = [
    "qkv", "proj", "linear_fc1", "linear_fc2",
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
    "gate_proj", "up_proj", "down_proj",
]
ASSISTANT_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
STRESS_SEED = 20261219
STEP_DIR_RE = re.compile(r"^step_(\d+)$")


class InsertionDataset(Dataset):
    def __init__(self, rows, image_root: Path, *, augment=False, stress=False):
        self.rows = rows
        self.image_root = image_root
        self.augment = augment
        self.stress = stress
        self._rngs = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(self.image_root / row["image"]) as im:
            if list(im.size) != row["meta"]["resolution"]:
                raise ValueError(f"Image size differs from manifest: {row['image']}")
            img = im.convert("RGB")
        if self.stress:
            rng, np_rng = make_deterministic_rngs(row["image"], seed=STRESS_SEED)
            severity = "moderate" if rng.random() < 0.5 else "hard"
        elif self.augment:
            if self._rngs is None:
                seed = torch.initial_seed()
                self._rngs = random.Random(seed), np.random.default_rng(seed)
            rng, np_rng = self._rngs
            severity = None
        else:
            return img, row
        img, target, meta = augment_sample(img, row["meta"], rng, np_rng, severity=severity)
        return img, dict(row, target=target, meta=meta)


class TrainCollator:
    def __init__(self, processor):
        self.processor = processor
        self.prompt = make_prompt_text(processor)
        self.prefix_ids = processor.tokenizer.encode(ASSISTANT_PREFIX, add_special_tokens=False)

    def __call__(self, batch):
        self.processor.tokenizer.padding_side = "right"
        images, rows = zip(*batch)
        texts = [self.prompt + row["target"] + "<|im_end|>\n" for row in rows]
        inputs = self.processor(text=texts, images=list(images), padding=True, return_tensors="pt")
        labels = inputs["input_ids"].clone()
        labels[inputs["attention_mask"] == 0] = -100
        n = len(self.prefix_ids)
        for i, ids in enumerate(inputs["input_ids"].tolist()):
            for start in range(len(ids) - n, -1, -1):
                if ids[start:start+n] == self.prefix_ids:
                    labels[i, :start+n] = -100
                    break
            else:
                raise RuntimeError("Assistant prefix marker not found in tokenized training sample.")
        inputs["labels"] = labels
        return inputs


class EvalCollator:
    def __init__(self, processor):
        self.processor = processor
        self.prompt = make_prompt_text(processor)

    def __call__(self, batch):
        self.processor.tokenizer.padding_side = "left"
        images, rows = zip(*batch)
        inputs = self.processor(text=[self.prompt] * len(rows), images=list(images), padding=True, return_tensors="pt")
        return inputs, rows


class SparseTargetCausalLM(torch.nn.Module):
    """Run the backbone via DDP but compute vocabulary logits only for supervised tokens."""

    def __init__(self, peft_model):
        super().__init__()
        self.peft_model = peft_model

    def forward(self, labels, **inputs):
        base = self.peft_model.get_base_model()
        hidden = base.model(**inputs, use_cache=False)[0][:, :-1, :]
        shift_labels = labels[:, 1:]
        valid = shift_labels != -100
        return F.cross_entropy(base.lm_head(hidden[valid]).float(), shift_labels[valid])


@torch.no_grad()
def evaluate(model, processor, loader, rows, device, rank, world_size):
    model.eval()
    generator = FrameGenerator(model, processor, prefix_cache=False)
    torch.cuda.reset_peak_memory_stats(device)
    local = []
    for inputs, samples in loader:
        ids = generator.generate(inputs.to(device, non_blocking=True), MAX_NEW_TOKENS)
        local.extend(score_batch(processor.batch_decode(ids, skip_special_tokens=True), samples))
    set_use_cache(model, False)
    model.train()

    parts = [None] * world_size if rank == 0 else None
    if world_size > 1:
        dist.gather_object(local, parts, dst=0)
    else:
        parts = [local]
    if rank != 0:
        return None, None
    records = merge_rank_records(parts, rows)
    summary = summarize_records(records)
    summary.update(grouped_metrics(records))
    summary["eval_peak_vram_gib"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2)
    return summary, records


def checkpoint_score(result, with_stress):
    """Compare unrounded Dev rates. Only an exact tie can be broken by the same Stress metric."""
    score = (result[PRIMARY_METRIC],)
    if with_stress:
        score += (result[f"stress_{PRIMARY_METRIC}"],)
    if not all(0 <= value <= 1 for value in score):
        raise ValueError(f"Invalid checkpoint score: {score}")
    return score


def log_metrics(writer, tag, summary, step):
    print(
        f"[{tag} step {step}] {PRIMARY_METRIC}={summary[PRIMARY_METRIC]:.4%} "
        f"({summary['passed_count']}/{summary['count']}) plug_px={summary['plug_err_px']} "
        f"socket_px={summary['socket_err_px']} yaw_deg={summary['yaw_err_deg']} "
        f"box={summary['quad_center_edge_counts']} yaw_gt45={summary['yaw_error_gt45_count']}",
        flush=True,
    )
    for key, value in summary.items():
        if isinstance(value, (int, float)):
            writer.add_scalar(f"{tag}/{key}", value, step)
        elif key == "quad_center_edge_counts" or key.endswith(("_err_px", "_err_deg")):
            for name, number in value.items():
                if number is not None:
                    writer.add_scalar(f"{tag}/{key}/{name}", number, step)


def _validate_checkpoint_dir(ckpt_dir: Path, expected_step: int, expected_run_sig: dict):
    required = ["READY", "trainer_state.pt", "adapter_config.json"]
    if not all((ckpt_dir / name).is_file() for name in required):
        return None
    if not any((ckpt_dir / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        return None
    try:
        state = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        if int(state["global_step"]) != expected_step or not load_peft_weights(str(ckpt_dir), device="cpu"):
            raise ValueError("Incorrect step or empty adapter")
    except (OSError, EOFError, KeyError, ValueError, RuntimeError, pickle.UnpicklingError, SafetensorError) as exc:
        print(f"Skipping corrupted checkpoint {ckpt_dir.name}: {exc}", flush=True)
        return None
    if state.get("run_signature") != expected_run_sig:
        raise RuntimeError(f"Checkpoint {ckpt_dir.name} signature mismatch. Use a fresh --output-dir.")
    return state


def find_latest_checkpoint(checkpoints_root: Path, expected_run_sig: dict, resume: str):
    candidates = []
    for d in checkpoints_root.iterdir():
        m = STEP_DIR_RE.match(d.name) if d.is_dir() else None
        if m:
            candidates.append((int(m.group(1)), d))
    if resume == "never" and candidates:
        raise RuntimeError(f"Found checkpoints in {checkpoints_root} with --resume never. Use a fresh --output-dir.")
    for step, d in sorted(candidates, reverse=True):
        if _validate_checkpoint_dir(d, step, expected_run_sig) is not None:
            return d
    if candidates or resume == "required":
        raise RuntimeError(f"No usable matching checkpoint in {checkpoints_root}")
    return None


def save_lora_checkpoint(raw_model, processor, optimizer, scheduler, ckpt_dir: Path, state: dict):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "READY").unlink(missing_ok=True)
    raw_model.save_pretrained(ckpt_dir)
    processor.save_pretrained(ckpt_dir)
    torch.save(
        {**state, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
        ckpt_dir / "trainer_state.pt",
    )
    (ckpt_dir / "READY").write_text(f"step={state['global_step']}\n", encoding="utf8")
    # Retain optimizer state only on the two newest complete checkpoints, keeping every adapter.
    step_dirs = []
    for d in ckpt_dir.parent.iterdir():
        m = STEP_DIR_RE.match(d.name) if d.is_dir() else None
        if m and (d / "READY").is_file() and (d / "trainer_state.pt").is_file():
            step_dirs.append((int(m.group(1)), d))
    for _, old_d in sorted(step_dirs, reverse=True)[2:]:
        (old_d / "trainer_state.pt").unlink()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--init-lora", type=Path, help="Warm-start from a LoRA checkpoint or an experiment with best.json")
    p.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--train-jsonl", type=Path, required=True)
    p.add_argument("--test-jsonl", type=Path, required=True, help="Dev manifest, not the frozen blind test")
    p.add_argument("--image-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--save-steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=8, help="per-GPU micro batch size")
    p.add_argument("--eval-batch-size", type=int, default=48)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=400)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--lora-alpha", type=int, default=128)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--stress-eval-samples", type=int, default=1580, help="Fixed-seed Dev stress subset (0 disables)")
    p.add_argument("--resume", choices=("auto", "never", "required"), default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-steps", type=int, default=20)
    args = p.parse_args(argv)
    if args.stress_eval_samples < 0:
        p.error("--stress-eval-samples cannot be negative")
    return args


def main():
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=45))
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = args.output_dir.resolve()
    ckpt_root = out_dir / "checkpoints"
    image_root = args.image_root.resolve()
    global_batch = args.batch_size * args.grad_accum * world_size
    run_signature = {
        "model_id": args.model_id,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_targets": QWEN35_LORA_TARGETS,
        "image_position": "last",
        "init_lora": str(args.init_lora) if args.init_lora else None,
        "lr": args.lr,
        "warmup_steps": args.warmup_steps,
        "max_steps": args.max_steps,
        "global_batch": global_batch,
        "batch_size": args.batch_size,
        "world_size": world_size,
        "seed": args.seed,
        "train_jsonl_sha256": sha256_file(args.train_jsonl),
        "test_jsonl_sha256": sha256_file(args.test_jsonl),
        "aug_profile": "sim2real",
        "primary_metric": PRIMARY_METRIC,
        "stress_eval_samples": args.stress_eval_samples,
    }
    latest_ckpt = None
    if rank == 0:
        ckpt_root.mkdir(parents=True, exist_ok=True)
        latest_ckpt = find_latest_checkpoint(ckpt_root, run_signature, args.resume)
    if world_size > 1:
        bcast = [latest_ckpt]
        dist.broadcast_object_list(bcast, src=0)
        latest_ckpt = bcast[0]

    resume_state = None
    if latest_ckpt is not None:
        resume_state = torch.load(latest_ckpt / "trainer_state.pt", map_location="cpu", weights_only=False)
        if resume_state["global_step"] >= args.max_steps:
            if rank == 0:
                print(f"Validated {latest_ckpt.name} already reached max_steps={args.max_steps}.", flush=True)
            if world_size > 1:
                dist.destroy_process_group()
            return

    best_path = out_dir / "best.json"
    best_score = None
    if rank == 0:
        if best_path.is_file():
            if latest_ckpt is None:
                raise RuntimeError(f"Found {best_path} without a matching checkpoint. Use a fresh --output-dir.")
            try:
                best = json.loads(best_path.read_text(encoding="utf8"))
                best_score = checkpoint_score(best, args.stress_eval_samples > 0)
                print(f"Restoring best step={best['step']} score={best_score}", flush=True)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Incompatible best checkpoint metadata: {best_path}") from exc
        (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf8")

    train_rows = load_manifest(args.train_jsonl)
    test_rows = load_manifest(args.test_jsonl)
    processor = AutoProcessor.from_pretrained(args.model_id, local_files_only=args.local_files_only)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    base = AutoModelForImageTextToText.from_pretrained(
        args.model_id, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=args.local_files_only,
    )
    set_use_cache(base, False)
    if args.grad_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model = get_peft_model(base, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=QWEN35_LORA_TARGETS, bias="none", task_type="CAUSAL_LM",
    ))
    adapter_dir = latest_ckpt or args.init_lora
    if adapter_dir is not None:
        if (adapter_dir / "best.json").is_file():
            pointer = json.loads((adapter_dir / "best.json").read_text(encoding="utf8"))
            adapter_dir = adapter_dir / pointer["checkpoint"]
        if not (adapter_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")
        weights = load_peft_weights(str(adapter_dir), device="cpu")
        incompat = set_peft_model_state_dict(peft_model, weights)
        missing = [k for k in incompat.missing_keys if "lora_" in k]
        if missing or incompat.unexpected_keys:
            raise RuntimeError(f"Adapter mismatch {adapter_dir}: missing={missing[:5]}, unexpected={incompat.unexpected_keys[:5]}")
        if rank == 0:
            print(f"Loaded LoRA adapter from {adapter_dir}", flush=True)
    if rank == 0:
        peft_model.print_trainable_parameters()
    model = SparseTargetCausalLM(peft_model).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    def loader_options(workers):
        options = dict(num_workers=workers, pin_memory=True)
        if workers:
            options.update(persistent_workers=True, prefetch_factor=2, multiprocessing_context="spawn")
        return options

    train_ds = InsertionDataset(train_rows, image_root, augment=True)
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=True,
        collate_fn=TrainCollator(processor), **loader_options(args.num_workers),
    )
    if not len(train_loader):
        raise RuntimeError(f"Empty train loader: {len(train_rows)} samples, world={world_size}, batch={args.batch_size}")

    def dev_loader(rows, *, stress=False):
        return DataLoader(
            InsertionDataset(rows[rank::world_size], image_root, stress=stress),
            batch_size=args.eval_batch_size, collate_fn=EvalCollator(processor),
            **loader_options(min(2, args.num_workers)),
        )

    eval_loader = dev_loader(test_rows)
    stress_rows = make_stratified_subset(test_rows, args.stress_eval_samples, random.Random(STRESS_SEED))
    stress_loader = dev_loader(stress_rows, stress=True) if stress_rows else None

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay, fused=True,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, args.max_steps)
    global_step, epoch, skip_batches = 0, 1, 0
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        global_step = resume_state["global_step"]
        epoch = resume_state["epoch"]
        skip_batches = resume_state["next_batch_in_epoch"]
        if skip_batches >= len(train_loader):
            epoch += 1
            skip_batches = 0
        del resume_state

    if rank == 0:
        print(
            f"Train={len(train_rows)} Dev={len(test_rows)} Stress={len(stress_rows)} world={world_size} "
            f"global_batch={global_batch} step={global_step}/{args.max_steps} epoch={epoch} skip={skip_batches}",
            flush=True,
        )
    writer = SummaryWriter(log_dir=str(out_dir / "tb")) if rank == 0 else None
    optimizer.zero_grad(set_to_none=True)
    running_loss = torch.zeros((), device=device)
    micro_count = accum_step = steps_since_log = 0
    t_interval = t_log = time.monotonic()
    while global_step < args.max_steps:
        sampler.set_epoch(epoch)
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        for batch_idx, batch in enumerate(train_loader):
            if batch_idx < skip_batches:
                continue
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            accum_step += 1
            is_sync = accum_step >= args.grad_accum
            sync_ctx = model.no_sync() if world_size > 1 and not is_sync else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**batch) / args.grad_accum
                loss.backward()
            running_loss += loss.detach() * args.grad_accum
            micro_count += 1
            if not is_sync:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            accum_step = 0
            global_step += 1
            steps_since_log += 1
            if global_step % args.log_steps == 0 or global_step == 1:
                avg_loss = running_loss / micro_count
                if world_size > 1:
                    dist.all_reduce(avg_loss, op=dist.ReduceOp.AVG)
                if rank == 0:
                    loss_value = avg_loss.item()
                    sps = steps_since_log * global_batch / (time.monotonic() - t_log)
                    mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"step={global_step}/{args.max_steps} epoch={epoch} loss={loss_value:.4f} lr={lr_now:.2e} "
                        f"grad_norm={grad_norm.item():.2f} samples/s={sps:.1f} peak_vram={mem_gb:.1f}GiB",
                        flush=True,
                    )
                    writer.add_scalar("train/loss", loss_value, global_step)
                    writer.add_scalar("train/lr", lr_now, global_step)
                    writer.add_scalar("train/grad_norm", grad_norm, global_step)
                    writer.add_scalar("train/samples_per_sec", sps, global_step)
                running_loss.zero_()
                micro_count = steps_since_log = 0
                t_log = time.monotonic()

            if global_step % args.save_steps == 0 or global_step == args.max_steps:
                train_sec = time.monotonic() - t_interval
                ckpt_dir = ckpt_root / f"step_{global_step:06d}"
                # Persist training progress before generative evaluation.
                if rank == 0:
                    state = {
                        "global_step": global_step, "epoch": epoch, "next_batch_in_epoch": batch_idx + 1,
                        "run_signature": run_signature,
                    }
                    save_lora_checkpoint(peft_model, processor, optimizer, scheduler, ckpt_dir, state)
                    print(f"Saved LoRA checkpoint: {ckpt_dir}", flush=True)
                if world_size > 1:
                    dist.barrier()

                metrics, records = evaluate(peft_model, processor, eval_loader, test_rows, device, rank, world_size)
                if stress_loader is not None:
                    stress, _ = evaluate(peft_model, processor, stress_loader, stress_rows, device, rank, world_size)
                if rank == 0:
                    log_metrics(writer, "eval", metrics, global_step)
                    candidate = {
                        "step": global_step, "checkpoint": f"checkpoints/{ckpt_dir.name}",
                        PRIMARY_METRIC: metrics[PRIMARY_METRIC],
                        "pass_plug_3px": metrics["pass_plug_3px"],
                        "pass_socket_3px": metrics["pass_socket_3px"],
                        "pass_yaw_3deg": metrics["pass_yaw_3deg"],
                    }
                    if stress_loader is not None:
                        log_metrics(writer, "eval_stress", stress, global_step)
                        metrics["dev_stress"] = stress
                        candidate[f"stress_{PRIMARY_METRIC}"] = stress[PRIMARY_METRIC]
                    (ckpt_dir / "eval_metrics.json").write_text(
                        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf8"
                    )
                    with (ckpt_dir / "eval_predictions.jsonl").open("w", encoding="utf8") as stream:
                        for record in records:
                            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    with (out_dir / "metrics.jsonl").open("a", encoding="utf8") as stream:
                        entry = {"step": global_step, "epoch": epoch, "train_sec": round(train_sec, 1), **metrics}
                        stream.write(json.dumps(entry, allow_nan=False) + "\n")
                    score = checkpoint_score(candidate, stress_loader is not None)
                    if best_score is None or score > best_score:
                        best_score = score
                        best_path.write_text(json.dumps(candidate, indent=2, allow_nan=False) + "\n", encoding="utf8")
                        print(f"Updated best pointer -> {ckpt_dir.name} (score={best_score})", flush=True)
                if world_size > 1:
                    dist.barrier()
                torch.cuda.reset_peak_memory_stats(device)
                t_interval = time.monotonic()
            if global_step >= args.max_steps:
                break
        skip_batches = 0
        epoch += 1

    if writer is not None:
        writer.close()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
