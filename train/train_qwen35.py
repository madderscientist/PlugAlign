"""Multi-GPU PyTorch DDP LoRA SFT + generative evaluation for Qwen/Qwen3.5-9B (Scheme B1)."""
import argparse
from collections import defaultdict
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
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
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

from sim2real_aug import augment_b1_sample, make_deterministic_rngs

# Vision blocks + VL merger + hybrid Gated DeltaNet / Gated Attention / FFN linear layers in Qwen3.5.
QWEN35_LORA_TARGETS = [
    "qkv", "proj", "linear_fc1", "linear_fc2",
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
    "gate_proj", "up_proj", "down_proj",
]

ASSISTANT_PREFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
EXPECTED_KEYS = frozenset(("plug", "socket", "yaw_deg"))


def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


def make_stratified_subset(rows, n_samples: int, seed: int = 20261219):
    if n_samples <= 0 or n_samples >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    by_fam = defaultdict(list)
    for r in rows:
        by_fam[r["meta"].get("family", "unknown")].append(r)
    fams = sorted(by_fam)
    for fam in fams:
        rng.shuffle(by_fam[fam])
    # Guarantee every family gets an even floor first, then top up proportionally.
    n_fams = max(1, len(fams))
    floor_k = max(1, min(25, n_samples // n_fams))
    chosen = []
    leftovers = []
    total = len(rows)
    for fam in fams:
        pool = by_fam[fam]
        target_k = min(len(pool), max(floor_k, round(len(pool) / total * n_samples)))
        take_floor = min(len(pool), floor_k)
        chosen.extend(pool[:take_floor])
        leftovers.extend(pool[take_floor:target_k])
    rng.shuffle(leftovers)
    if len(chosen) < n_samples:
        chosen.extend(leftovers[: n_samples - len(chosen)])
    rng.shuffle(chosen)
    return chosen[:n_samples]


HARD_FAMILIES = frozenset(("SFP", "Schuko", "DIN5", "XLR", "CEE"))


class HardBoostDistributedSampler(torch.utils.data.Sampler):
    """Deterministic DDP sampler: 100% of dataset once per epoch + bounded fraction of hard-slice extras
    sampled without replacement, globally shuffled and cleanly sharded across ranks.
    Preserves standard/near priors (<2% shift) and guarantees at most 2 appearances per sample per epoch.
    """

    def __init__(self, rows, boost_frac: float, num_replicas: int, rank: int, seed: int = 42):
        self.n = len(rows)
        self.boost_frac = float(boost_frac)
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0

        # Identify hard-slice indices from residual error analysis (narrow, large offset, large yaw, circular/rare plugs)
        hard_scores = []
        for idx, r in enumerate(rows):
            m = r.get("meta", {})
            w = 0.0
            if m.get("view_mode") == "narrow":
                w += 1.5
            if m.get("pixel_bin", -1) in (4, 5):
                w += 1.0
            if m.get("angle_bin", -1) == 4:
                w += 1.0
            if m.get("family", "") in HARD_FAMILIES:
                w += 1.5
            if int(m.get("occupied_neighbors", 0)) > 0:
                w += 1.0
            if w > 0.0:
                hard_scores.append((idx, w))
        self.hard_indices = [idx for idx, _ in hard_scores]
        self.hard_weights = [w for _, w in hard_scores]
        self.n_extra = min(len(self.hard_indices), int(round(self.n * self.boost_frac)))
        self.total_size = ((self.n + self.n_extra + num_replicas - 1) // num_replicas) * num_replicas
        self.num_samples = self.total_size // num_replicas

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 10007)
        indices = list(range(self.n))
        if self.n_extra > 0:
            probs = np.asarray(self.hard_weights, dtype=np.float64)
            probs /= probs.sum()
            extras = rng.choice(self.hard_indices, size=self.n_extra, replace=False, p=probs).tolist()
            indices.extend(extras)
        rng.shuffle(indices)
        # Pad deterministically to multiple of num_replicas
        if len(indices) < self.total_size:
            indices.extend(indices[: self.total_size - len(indices)])
        return iter(indices[self.rank : self.total_size : self.num_replicas])

    def __len__(self):
        return self.num_samples


class InsertionDataset(Dataset):
    def __init__(self, rows, image_root: Path, aug_profile: str = "none", deterministic_stress_seed: int | None = None):
        self.rows = rows
        self.image_root = image_root
        self.aug_profile = aug_profile
        self.deterministic_stress_seed = deterministic_stress_seed
        self._pid = None
        self._rng = None
        self._np_rng = None

    def _ensure_worker_rng(self):
        pid = os.getpid()
        if self._pid != pid or self._rng is None:
            seed = int.from_bytes(os.urandom(8), "little")
            self._rng = random.Random(seed)
            self._np_rng = np.random.default_rng(seed)
            self._pid = pid

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        p = Path(r["image"])
        img_path = p if p.is_absolute() else (self.image_root / p)
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        target = r["target"]
        meta = r["meta"]
        if self.deterministic_stress_seed is not None:
            rng, np_rng = make_deterministic_rngs(r["image"], seed=self.deterministic_stress_seed)
            sev = "moderate" if rng.random() < 0.5 else "hard"
            img, target, meta = augment_b1_sample(img, meta, rng, np_rng, severity=sev, enable_geometry=True)
        elif self.aug_profile in ("sim2real", "sim2real_v2"):
            self._ensure_worker_rng()
            img, target, meta = augment_b1_sample(
                img, meta, self._rng, self._np_rng, severity=None, profile=self.aug_profile, enable_geometry=True
            )
        return {
            "image": img,
            "system": r["system"],
            "prompt": r["prompt"],
            "target": target,
            "meta": meta,
        }


def make_prompt_text(processor, system_text: str, user_text: str) -> str:
    # Place static text instructions BEFORE the image so inference can reuse prefix KV cache
    # and Gated DeltaNet recurrent state across frames, and image tokens can attend to task instructions.
    messages = [
        {"role": "system", "content": system_text},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text + "\n"},
                {"type": "image"},
            ],
        },
    ]
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def find_subsequence(seq, subseq) -> int:
    n, m = len(seq), len(subseq)
    for start in range(n - m, -1, -1):
        if seq[start : start + m] == subseq:
            return start
    return -1


class TrainCollator:
    def __init__(self, processor, log_first=False):
        self.processor = processor
        self.prefix_ids = processor.tokenizer.encode(ASSISTANT_PREFIX, add_special_tokens=False)
        self._verified = not log_first
        self._prompt_cache = {}

    def _prompt(self, system_text: str, user_text: str) -> str:
        key = (system_text, user_text)
        res = self._prompt_cache.get(key)
        if res is None:
            res = make_prompt_text(self.processor, system_text, user_text)
            self._prompt_cache[key] = res
        return res

    def __call__(self, batch):
        self.processor.tokenizer.padding_side = "right"
        images = [item["image"] for item in batch]
        full_texts = [
            self._prompt(item["system"], item["prompt"])
            + item["target"]
            + "<|im_end|>\n"
            for item in batch
        ]
        inputs = self.processor(
            text=full_texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        m = len(self.prefix_ids)
        for i in range(input_ids.size(0)):
            seq = input_ids[i].tolist()
            pos = find_subsequence(seq, self.prefix_ids)
            if pos < 0:
                raise RuntimeError("Assistant prefix marker not found in tokenized training sample.")
            labels[i, : pos + m] = -100
            if not self._verified:
                unmasked = [tok for tok in labels[i].tolist() if tok != -100]
                decoded = self.processor.tokenizer.decode(unmasked, skip_special_tokens=False)
                print(f"[LabelCheck] unmasked target tokens ({len(unmasked)}): {decoded!r}", flush=True)
                self._verified = True

        inputs["labels"] = labels
        return inputs


class EvalCollator:
    def __init__(self, processor):
        self.processor = processor
        self._prompt_cache = {}

    def _prompt(self, system_text: str, user_text: str) -> str:
        key = (system_text, user_text)
        res = self._prompt_cache.get(key)
        if res is None:
            res = make_prompt_text(self.processor, system_text, user_text)
            self._prompt_cache[key] = res
        return res

    def __call__(self, batch):
        self.processor.tokenizer.padding_side = "left"
        images = [item["image"] for item in batch]
        prompts = [self._prompt(item["system"], item["prompt"]) for item in batch]
        inputs = self.processor(
            text=prompts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        metas = [item["meta"] for item in batch]
        targets = [item["target"] for item in batch]
        return inputs, metas, targets


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def parse_b1_prediction(text: str):
    """Strictly parse whole stripped response as exact Scheme B1 JSON."""
    raw = text.strip()
    if not raw or not (raw.startswith("{") and raw.endswith("}")):
        return None
    try:
        obj = json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")))
    except Exception:
        return None
    if not isinstance(obj, dict) or set(obj.keys()) != EXPECTED_KEYS:
        return None
    plug, sock, yaw = obj["plug"], obj["socket"], obj["yaw_deg"]
    if not (isinstance(plug, list) and len(plug) == 2 and all(_is_int(x) and 0 <= x <= 1000 for x in plug)):
        return None
    if not (isinstance(sock, list) and len(sock) == 2 and all(_is_int(x) and 0 <= x <= 1000 for x in sock)):
        return None
    if not (_is_int(yaw) and -45 <= yaw <= 45):
        return None
    return [float(plug[0]), float(plug[1])], [float(sock[0]), float(sock[1])], float(yaw)


def summarize_records(records):
    n = len(records)
    if n == 0:
        return {}
    valid = [r for r in records if r["valid"]]
    n_valid = len(valid)

    def _stats(vals):
        if not vals:
            return {"mean": None, "median": None, "p90": None}
        s = sorted(vals)
        p90_idx = min(len(s) - 1, int(0.9 * len(s)))
        return {
            "mean": round(sum(s) / len(s), 3),
            "median": round(statistics.median(s), 3),
            "p90": round(s[p90_idx], 3),
        }

    def _subset_metrics(sub):
        if not sub:
            return {"count": 0}
        sub_valid = [r for r in sub if r["valid"]]
        passed = sum(1 for r in sub_valid if r["delta_err_px"] <= 10.0 and r["yaw_err_deg"] <= 5.0)
        return {
            "count": len(sub),
            "json_valid_rate": round(len(sub_valid) / len(sub), 4),
            "pass_10px_5deg": round(passed / len(sub), 4),
            "delta_err_px": _stats([r["delta_err_px"] for r in sub_valid]),
            "yaw_err_deg": _stats([r["yaw_err_deg"] for r in sub_valid]),
        }

    passed_all = sum(1 for r in valid if r["delta_err_px"] <= 10.0 and r["yaw_err_deg"] <= 5.0)
    passed_5_3 = sum(1 for r in valid if r["delta_err_px"] <= 5.0 and r["yaw_err_deg"] <= 3.0)
    near_aligned = [r for r in records if r["gt_delta_norm_px"] < 10.0]
    narrow = [r for r in records if r["view_mode"] == "narrow"]
    crowded = [r for r in records if int(r.get("occupied_neighbors", 0)) > 0]
    empty_bg = [r for r in records if int(r.get("occupied_neighbors", 0)) == 0]
    families = sorted({r.get("family", "") for r in records if r.get("family")})
    by_family = (
        {fam: _subset_metrics([r for r in records if r.get("family") == fam]) for fam in families}
        if len(families) > 1
        else {}
    )

    res = {
        "count": n,
        "json_valid_rate": round(n_valid / n, 4),
        "pass_10px_5deg": round(passed_all / n, 4),
        "pass_5px_3deg": round(passed_5_3 / n, 4),
        "plug_err_px": _stats([r["plug_err_px"] for r in valid]),
        "socket_err_px": _stats([r["socket_err_px"] for r in valid]),
        "delta_err_px": _stats([r["delta_err_px"] for r in valid]),
        "yaw_err_deg": _stats([r["yaw_err_deg"] for r in valid]),
        "near_aligned": _subset_metrics(near_aligned),
        "narrow": _subset_metrics(narrow),
    }
    if crowded:
        res["crowded"] = _subset_metrics(crowded)
        res["empty"] = _subset_metrics(empty_bg)
    if by_family:
        res["by_family"] = by_family
    return res


class SparseTargetCausalLM(torch.nn.Module):
    """Run Qwen3.5 backbone via DDP.forward() and apply lm_head only on supervised target tokens."""

    def __init__(self, peft_model):
        super().__init__()
        self.peft_model = peft_model

    def forward(self, labels=None, **inputs):
        base = self.peft_model.get_base_model()
        outputs = base.model(**inputs, use_cache=False)
        hidden = outputs[0][:, :-1, :]
        shift_labels = labels[:, 1:]
        valid = shift_labels != -100
        logits = base.lm_head(hidden[valid]).float()
        return F.cross_entropy(logits, shift_labels[valid])


def unwrap_peft(model):
    m = model.module if isinstance(model, DDP) else model
    return m.peft_model if isinstance(m, SparseTargetCausalLM) else m


def set_use_cache(model, enabled: bool):
    cfg = model.config
    cfg.use_cache = enabled
    if hasattr(cfg, "text_config") and cfg.text_config is not None:
        cfg.text_config.use_cache = enabled


def resolve_eos_ids(processor):
    tok = processor.tokenizer
    candidates = [
        tok.eos_token_id,
        tok.convert_tokens_to_ids("<|im_end|>"),
        tok.convert_tokens_to_ids("<|endoftext|>"),
    ]
    eos_ids = []
    for tid in candidates:
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)
    if not eos_ids:
        raise RuntimeError("Could not resolve valid EOS token IDs for generation.")
    return eos_ids


@torch.no_grad()
def evaluate(model, processor, eval_loader, eos_ids, expected_total, device, world_size):
    raw_model = unwrap_peft(model)
    raw_model.eval()
    set_use_cache(raw_model, True)
    torch.cuda.reset_peak_memory_stats(device)

    local_records = []
    for inputs, metas, targets in eval_loader:
        inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen_ids = raw_model.generate(
                **inputs,
                max_new_tokens=48,
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_ids,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
        new_tokens = gen_ids[:, prompt_len:]
        texts = processor.batch_decode(new_tokens, skip_special_tokens=True)
        for text, meta, target in zip(texts, metas, targets):
            w, h = meta["resolution"]
            gt_tip = meta["tip_px"]
            gt_sock = meta["target_px"]
            gt_delta = meta["delta_px"]
            gt_yaw = float(meta["yaw_deg"])
            gt_delta_norm = math.hypot(gt_delta[0], gt_delta[1])

            parsed = parse_b1_prediction(text)
            if parsed is None:
                local_records.append({
                    "valid": False,
                    "pred_text": text,
                    "target": target,
                    "family": meta.get("family", ""),
                    "view_mode": meta["view_mode"],
                    "pixel_bin": meta.get("pixel_bin", -1),
                    "angle_bin": meta.get("angle_bin", -1),
                    "occupied_neighbors": int(meta.get("occupied_neighbors", 0)),
                    "gt_delta_norm_px": gt_delta_norm,
                })
                continue

            pred_plug_1k, pred_sock_1k, pred_yaw = parsed
            pred_tip = [pred_plug_1k[0] / 1000.0 * w, pred_plug_1k[1] / 1000.0 * h]
            pred_sock = [pred_sock_1k[0] / 1000.0 * w, pred_sock_1k[1] / 1000.0 * h]
            pred_delta = [pred_sock[0] - pred_tip[0], pred_sock[1] - pred_tip[1]]

            plug_err = math.hypot(pred_tip[0] - gt_tip[0], pred_tip[1] - gt_tip[1])
            sock_err = math.hypot(pred_sock[0] - gt_sock[0], pred_sock[1] - gt_sock[1])
            delta_err = math.hypot(pred_delta[0] - gt_delta[0], pred_delta[1] - gt_delta[1])
            yaw_diff = abs(pred_yaw - gt_yaw)
            if meta.get("family") == "Hex":
                yaw_diff = abs((pred_yaw - gt_yaw + 30.0) % 60.0 - 30.0)

            local_records.append({
                "valid": True,
                "pred_text": text,
                "target": target,
                "family": meta.get("family", ""),
                "view_mode": meta["view_mode"],
                "pixel_bin": meta.get("pixel_bin", -1),
                "angle_bin": meta.get("angle_bin", -1),
                "occupied_neighbors": int(meta.get("occupied_neighbors", 0)),
                "gt_delta_norm_px": gt_delta_norm,
                "plug_err_px": plug_err,
                "socket_err_px": sock_err,
                "delta_err_px": delta_err,
                "yaw_err_deg": yaw_diff,
            })

    if world_size > 1:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local_records)
        all_records = [r for part in gathered for r in part]
    else:
        all_records = local_records

    if len(all_records) != expected_total:
        raise RuntimeError(f"Eval count mismatch: gathered {len(all_records)} != expected {expected_total}")

    eval_peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    set_use_cache(raw_model, False)
    raw_model.train()
    summary = summarize_records(all_records)
    summary["eval_peak_vram_gib"] = round(eval_peak_gb, 2)
    return summary, all_records


STEP_DIR_RE = re.compile(r"^step_(\d+)$")


def _validate_checkpoint_dir(ckpt_dir: Path, expected_step: int, expected_run_sig: dict):
    required = ["READY", "trainer_state.pt", "adapter_config.json"]
    if not all((ckpt_dir / name).is_file() for name in required):
        return None
    has_weights = (ckpt_dir / "adapter_model.safetensors").is_file() or (ckpt_dir / "adapter_model.bin").is_file()
    if not has_weights:
        return None
    try:
        state = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
        if int(state.get("global_step", -1)) != expected_step:
            return None
        saved_sig = state.get("run_signature")
        if saved_sig is not None and saved_sig != expected_run_sig:
            raise RuntimeError(
                f"Checkpoint {ckpt_dir.name} signature mismatch:\n  saved={saved_sig}\n  current={expected_run_sig}"
            )
        # Verify adapter weights file is readable and non-empty before accepting this checkpoint.
        weights = load_peft_weights(str(ckpt_dir), device="cpu")
        if not weights:
            return None
    except RuntimeError:
        raise
    except Exception as exc:
        print(f"Skipping corrupted checkpoint {ckpt_dir.name}: {exc}", flush=True)
        return None
    return state


def find_latest_checkpoint(checkpoints_root: Path, expected_run_sig: dict):
    if not checkpoints_root.is_dir():
        return None, None
    candidates = []
    for d in checkpoints_root.iterdir():
        if not d.is_dir():
            continue
        m = STEP_DIR_RE.match(d.name)
        if m:
            candidates.append((int(m.group(1)), d))
    # Inspect descending by step so a corrupted newest checkpoint falls back cleanly to an earlier valid one.
    for step, d in sorted(candidates, key=lambda x: x[0], reverse=True):
        state = _validate_checkpoint_dir(d, step, expected_run_sig)
        if state is not None:
            return d, state
    return None, None


def save_lora_checkpoint(raw_model, processor, optimizer, scheduler, ckpt_dir: Path, state: dict):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Save LoRA adapter only (never full base model weights).
    raw_model.save_pretrained(ckpt_dir)
    processor.save_pretrained(ckpt_dir)
    torch.save(
        {
            **state,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        ckpt_dir / "trainer_state.pt",
    )
    # Completion marker written last so interrupted uploads are never treated as valid checkpoints.
    (ckpt_dir / "READY").write_text(f"step={state['global_step']}\n", encoding="utf8")
    # Retain optimizer state only on the 2 newest valid checkpoints (all LoRA adapters remain intact).
    ckpt_root = ckpt_dir.parent
    step_dirs = []
    for d in ckpt_root.iterdir():
        m = STEP_DIR_RE.match(d.name) if d.is_dir() else None
        if m and (d / "READY").is_file() and (d / "trainer_state.pt").is_file():
            step_dirs.append((int(m.group(1)), d))
    for _, old_d in sorted(step_dirs, key=lambda x: x[0], reverse=True)[2:]:
        try:
            (old_d / "trainer_state.pt").unlink()
        except OSError:
            pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    p.add_argument("--init-lora", type=Path, default=None, help="Optional LoRA checkpoint dir (or exp dir containing best.json) for warm-start when starting fresh")
    p.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--train-jsonl", type=Path, required=True)
    p.add_argument("--test-jsonl", type=Path, required=True)
    p.add_argument("--image-root", type=Path, required=True, help="Root directory for resolving relative image paths in *_qwen.jsonl")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-steps", type=int, default=10000, help="Total optimizer update steps")
    p.add_argument("--save-steps", type=int, default=1000, help="Save LoRA checkpoint & evaluate every N steps")
    p.add_argument("--batch-size", type=int, default=8, help="per-GPU micro batch size")
    p.add_argument("--eval-batch-size", type=int, default=16, help="per-GPU eval generation batch size")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--aug-profile", choices=("none", "sim2real", "sim2real_v2"), default="none", help="Online training augmentation profile")
    p.add_argument("--hard-boost-frac", type=float, default=0.0, help="Extra fraction of hard-slice samples drawn without replacement per epoch (e.g. 0.10)")
    p.add_argument("--stress-eval-samples", type=int, default=-1, help="Fixed-seed stratified dev stress eval count (-1: 1000 for sim2real* else 0)")
    p.add_argument("--clean-gate", type=float, default=0.978, help="Minimum clean pass@10px5deg gate for stress-ranked best.json selection")
    p.add_argument("--resume", choices=("auto", "never", "required"), default="auto", help="Checkpoint resume policy (auto refuses mismatched existing checkpoints)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-steps", type=int, default=20)
    args = p.parse_args()
    if args.stress_eval_samples < 0:
        args.stress_eval_samples = 1000 if args.aug_profile.startswith("sim2real") else 0

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    # Set CUDA device BEFORE initializing NCCL, with generous 45m timeout for checkpoint I/O.
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=45))
    set_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if is_main():
        print(f"Worker python={sys.executable} world_size={world_size}", flush=True)

    out_dir = args.output_dir.resolve()
    ckpt_root = out_dir / "checkpoints"
    image_root = args.image_root.resolve()
    global_batch = args.batch_size * args.grad_accum * world_size

    if not args.train_jsonl.is_file() or not args.test_jsonl.is_file():
        raise FileNotFoundError(f"Both train and test manifests are required: {args.train_jsonl}, {args.test_jsonl}")

    def _file_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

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
        "world_size": world_size,
        "seed": args.seed,
        "train_jsonl_sha256": _file_sha256(args.train_jsonl),
        "test_jsonl_sha256": _file_sha256(args.test_jsonl),
    }
    if args.aug_profile != "none":
        run_signature["aug_profile"] = args.aug_profile
    if args.hard_boost_frac > 0.0:
        run_signature["hard_boost_frac"] = args.hard_boost_frac

    # Select and validate latest checkpoint on rank 0, then broadcast decision to all ranks.
    ckpt_path_str = None
    if is_main():
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_root.mkdir(exist_ok=True)
        existing_steps = [d for d in ckpt_root.iterdir() if d.is_dir() and STEP_DIR_RE.match(d.name)]
        if args.resume == "never":
            if existing_steps:
                raise RuntimeError(
                    f"--resume never specified, but {ckpt_root} already contains {len(existing_steps)} checkpoint(s). "
                    "Use a fresh --output-dir or clean old checkpoints."
                )
            latest_ckpt = None
        else:
            latest_ckpt, _ = find_latest_checkpoint(ckpt_root, run_signature)
            if latest_ckpt is None and existing_steps:
                raise RuntimeError(
                    f"Existing checkpoints in {ckpt_root} do not match the current run signature "
                    "(dataset, lr, LoRA rank/dropout, or batch config changed). Use a new --output-dir."
                )
            if latest_ckpt is None and args.resume == "required":
                raise RuntimeError(f"--resume required specified, but no matching checkpoint found in {ckpt_root}.")
        ckpt_path_str = str(latest_ckpt) if latest_ckpt is not None else ""
    if world_size > 1:
        bcast = [ckpt_path_str]
        dist.broadcast_object_list(bcast, src=0)
        ckpt_path_str = bcast[0]

    latest_ckpt = Path(ckpt_path_str) if ckpt_path_str else None
    resume_state = None
    if latest_ckpt is not None:
        resume_state = torch.load(latest_ckpt / "trainer_state.pt", map_location="cpu", weights_only=False)
        if int(resume_state["global_step"]) >= args.max_steps:
            if is_main():
                print(
                    f"Validated checkpoint {latest_ckpt.name} already reached step {resume_state['global_step']} "
                    f">= max_steps={args.max_steps}. Nothing to do.",
                    flush=True,
                )
            if world_size > 1:
                dist.destroy_process_group()
            return

    if is_main():
        (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf8")

    processor = AutoProcessor.from_pretrained(args.model_id, local_files_only=args.local_files_only)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    eos_ids = resolve_eos_ids(processor)

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=args.local_files_only,
    )
    set_use_cache(model, False)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=QWEN35_LORA_TARGETS,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    if latest_ckpt is not None:
        adapter_weights = load_peft_weights(str(latest_ckpt), device="cpu")
        incompat = set_peft_model_state_dict(peft_model, adapter_weights)
        unexpected = getattr(incompat, "unexpected_keys", [])
        missing_lora = [k for k in getattr(incompat, "missing_keys", []) if "lora_" in k]
        if unexpected or missing_lora:
            raise RuntimeError(f"Adapter key mismatch loading {latest_ckpt}: missing_lora={missing_lora[:5]}, unexpected={unexpected[:5]}")
        if is_main():
            print(f"Resumed verified LoRA adapter weights from {latest_ckpt}", flush=True)
    elif args.init_lora is not None:
        init_dir = args.init_lora.resolve()
        if (init_dir / "best.json").is_file() and not (init_dir / "adapter_config.json").is_file():
            best_ptr = json.loads((init_dir / "best.json").read_text(encoding="utf8"))
            init_dir = (init_dir / best_ptr["checkpoint"]).resolve()
        if not (init_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(f"--init-lora checkpoint missing adapter_config.json: {init_dir}")
        adapter_weights = load_peft_weights(str(init_dir), device="cpu")
        incompat = set_peft_model_state_dict(peft_model, adapter_weights)
        unexpected = getattr(incompat, "unexpected_keys", [])
        missing_lora = [k for k in getattr(incompat, "missing_keys", []) if "lora_" in k]
        if unexpected or missing_lora:
            raise RuntimeError(f"Warm-start adapter key mismatch loading {init_dir}: missing_lora={missing_lora[:5]}, unexpected={unexpected[:5]}")
        if is_main():
            print(f"Warm-started LoRA adapter weights from {init_dir} (fresh optimizer & schedule)", flush=True)
    if is_main():
        peft_model.print_trainable_parameters()
        print(f"Generation EOS IDs: {eos_ids} (pad={processor.tokenizer.pad_token_id})", flush=True)

    wrapped = SparseTargetCausalLM(peft_model).to(device)
    model = DDP(wrapped, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False) if world_size > 1 else wrapped

    train_rows = load_jsonl(args.train_jsonl)
    test_rows = load_jsonl(args.test_jsonl)
    if not train_rows or not test_rows:
        raise RuntimeError(f"Empty dataset manifest: train={len(train_rows)}, test={len(test_rows)}")

    train_ds = InsertionDataset(train_rows, image_root, aug_profile=args.aug_profile)
    if args.hard_boost_frac > 0.0:
        sampler = HardBoostDistributedSampler(
            train_rows, boost_frac=args.hard_boost_frac, num_replicas=world_size, rank=rank, seed=args.seed
        )
        if is_main():
            print(
                f"HardBoostDistributedSampler enabled: base={len(train_rows)}, extra={sampler.n_extra} "
                f"(+{args.hard_boost_frac*100:.1f}%), hard_pool={len(sampler.hard_indices)}",
                flush=True,
            )
    else:
        sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if world_size > 1 else None
    # Use spawn multiprocessing context so DataLoader workers never fork after CUDA/NCCL initialization.
    train_loader_kwargs = (
        dict(persistent_workers=True, prefetch_factor=2, multiprocessing_context="spawn")
        if args.num_workers > 0
        else {}
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=TrainCollator(processor, log_first=is_main()),
        **train_loader_kwargs,
    )
    if len(train_loader) == 0:
        raise RuntimeError(
            f"Empty train_loader (train samples={len(train_rows)}, world_size={world_size}, "
            f"batch_size={args.batch_size}, drop_last=True). Reduce --batch-size or add more training samples."
        )

    eval_workers = min(2, args.num_workers)
    eval_loader_kwargs = (
        dict(persistent_workers=True, prefetch_factor=2, multiprocessing_context="spawn")
        if eval_workers > 0
        else {}
    )
    eval_loader = DataLoader(
        InsertionDataset(test_rows[rank::world_size], image_root),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=eval_workers,
        pin_memory=True,
        collate_fn=EvalCollator(processor),
        **eval_loader_kwargs,
    )
    stress_rows = make_stratified_subset(test_rows, args.stress_eval_samples, seed=20261219) if args.stress_eval_samples > 0 else []
    stress_eval_loader = (
        DataLoader(
            InsertionDataset(stress_rows[rank::world_size], image_root, deterministic_stress_seed=20261219),
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=eval_workers,
            pin_memory=True,
            collate_fn=EvalCollator(processor),
            **eval_loader_kwargs,
        )
        if stress_rows
        else None
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
        fused=True,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, args.max_steps)

    def _rank_score(clean_m: dict, stress_m: dict | None):
        dm = clean_m["delta_err_px"]["mean"]
        delta_val = float("inf") if dm is None else float(dm)
        cp = float(clean_m["pass_10px_5deg"])
        if stress_m is not None:
            gate_ok = 1 if cp >= args.clean_gate else 0
            return (gate_ok, float(stress_m.get("pass_5px_3deg", 0.0)), float(stress_m.get("pass_10px_5deg", 0.0)), cp, -delta_val)
        return (cp, -delta_val)

    global_step = 0
    epoch = 1
    skip_batches = 0
    best_score = (-1, -1.0, -1.0, -1.0, float("-inf")) if stress_eval_loader is not None else (-1.0, float("-inf"))
    best_step = 0

    best_ptr_path = out_dir / "best.json"
    if best_ptr_path.is_file():
        try:
            best_ptr = json.loads(best_ptr_path.read_text(encoding="utf8"))
            dm = best_ptr.get("delta_err_px_mean")
            delta_val = float("inf") if dm is None else float(dm)
            cp = float(best_ptr["pass_10px_5deg"])
            if stress_eval_loader is not None:
                if "stress_pass_5px_3deg" in best_ptr:
                    gate_ok = 1 if cp >= args.clean_gate else 0
                    best_score = (gate_ok, float(best_ptr["stress_pass_5px_3deg"]), float(best_ptr.get("stress_pass_10px_5deg", 0.0)), cp, -delta_val)
                    best_step = int(best_ptr["step"])
            else:
                best_score = (cp, -delta_val)
                best_step = int(best_ptr["step"])
        except Exception:
            pass

    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        global_step = int(resume_state["global_step"])
        epoch = int(resume_state.get("epoch", 1))
        skip_batches = int(resume_state.get("next_batch_in_epoch", 0))
        if skip_batches >= len(train_loader):
            epoch += 1
            skip_batches = 0
        if is_main():
            print(
                f"Restored trainer state: step={global_step}/{args.max_steps} epoch={epoch} "
                f"resume_batch={skip_batches}/{len(train_loader)} lr={scheduler.get_last_lr()[0]:.2e} "
                f"best_step={best_step} best_pass={best_score[0]:.4f}",
                flush=True,
            )

    if is_main():
        print(
            f"Train={len(train_rows)} Test={len(test_rows)} | world={world_size} "
            f"global_batch={global_batch} max_steps={args.max_steps} save_steps={args.save_steps} (LoRA-only)",
            flush=True,
        )

    writer = SummaryWriter(log_dir=str(out_dir / "tb")) if is_main() else None
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    micro_count = 0
    accum_step = 0
    t_interval = time.monotonic()
    t_log = time.monotonic()
    steps_since_log = 0

    while global_step < args.max_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        torch.cuda.reset_peak_memory_stats(device)

        for batch_idx, batch in enumerate(train_loader):
            if batch_idx < skip_batches:
                continue
            if global_step >= args.max_steps:
                break
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            accum_step += 1
            is_sync = accum_step >= args.grad_accum
            sync_ctx = model.no_sync() if (world_size > 1 and not is_sync) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**batch) / args.grad_accum
                loss.backward()
            running_loss += loss.item() * args.grad_accum
            micro_count += 1

            if not is_sync:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            accum_step = 0
            global_step += 1
            steps_since_log += 1

            if global_step % args.log_steps == 0 or global_step == 1:
                avg_loss = running_loss / max(1, micro_count)
                loss_t = torch.tensor([avg_loss], device=device)
                if world_size > 1:
                    dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
                if is_main():
                    dt_log = max(1e-6, time.monotonic() - t_log)
                    sps = steps_since_log * global_batch / dt_log
                    mem_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    res_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"step={global_step}/{args.max_steps} epoch={epoch} "
                        f"loss={loss_t.item():.4f} lr={lr_now:.2e} grad_norm={grad_norm:.2f} "
                        f"samples/s={sps:.1f} peak_vram={mem_gb:.1f}GiB(res={res_gb:.1f})",
                        flush=True,
                    )
                    writer.add_scalar("train/loss", loss_t.item(), global_step)
                    writer.add_scalar("train/lr", lr_now, global_step)
                    writer.add_scalar("train/grad_norm", grad_norm, global_step)
                    writer.add_scalar("train/samples_per_sec", sps, global_step)
                running_loss = 0.0
                micro_count = 0
                steps_since_log = 0
                t_log = time.monotonic()

            if global_step % args.save_steps == 0 or global_step == args.max_steps:
                train_sec = time.monotonic() - t_interval
                ckpt_dir = ckpt_root / f"step_{global_step:06d}"

                # Save LoRA checkpoint BEFORE evaluation so an eval issue never loses 1,000 steps of training.
                if is_main():
                    raw_model = unwrap_peft(model)
                    state = {
                        "global_step": global_step,
                        "epoch": epoch,
                        "next_batch_in_epoch": batch_idx + 1,
                        "run_signature": run_signature,
                    }
                    save_lora_checkpoint(raw_model, processor, optimizer, scheduler, ckpt_dir, state)
                    print(f"Saved LoRA checkpoint: {ckpt_dir}", flush=True)

                if world_size > 1:
                    dist.barrier()

                t_ev = time.monotonic()
                metrics, eval_records = evaluate(
                    model, processor, eval_loader, eos_ids, len(test_rows), device, world_size
                )
                stress_metrics = None
                if stress_eval_loader is not None:
                    stress_metrics, _ = evaluate(
                        model, processor, stress_eval_loader, eos_ids, len(stress_rows), device, world_size
                    )
                    metrics["dev_stress"] = stress_metrics
                if is_main():
                    stress_str = ""
                    if stress_metrics is not None:
                        stress_str = (
                            f" | stress(n={len(stress_rows)}): pass10_5={stress_metrics['pass_10px_5deg']:.3f} "
                            f"pass5_3={stress_metrics['pass_5px_3deg']:.3f} "
                            f"dpx={stress_metrics['delta_err_px']['mean']} yaw={stress_metrics['yaw_err_deg']['mean']}"
                        )
                    crowded_str = (
                        f" crowded={metrics['crowded'].get('pass_10px_5deg')}"
                        if "crowded" in metrics
                        else ""
                    )
                    print(
                        f"[Eval step {global_step}] (train={train_sec:.1f}s eval={time.monotonic() - t_ev:.1f}s "
                        f"eval_vram={metrics.get('eval_peak_vram_gib')}GiB) "
                        f"valid={metrics['json_valid_rate']:.3f} pass@10px5deg={metrics['pass_10px_5deg']:.3f} "
                        f"pass@5px3deg={metrics['pass_5px_3deg']:.3f} "
                        f"delta_px={metrics['delta_err_px']} yaw_deg={metrics['yaw_err_deg']} "
                        f"near={metrics['near_aligned'].get('pass_10px_5deg')} "
                        f"narrow={metrics['narrow'].get('pass_10px_5deg')}{crowded_str}{stress_str}",
                        flush=True,
                    )
                    writer.add_scalar("eval/pass_10px_5deg", metrics["pass_10px_5deg"], global_step)
                    writer.add_scalar("eval/pass_5px_3deg", metrics["pass_5px_3deg"], global_step)
                    if metrics["delta_err_px"]["mean"] is not None:
                        writer.add_scalar("eval/delta_err_px_mean", metrics["delta_err_px"]["mean"], global_step)
                    if metrics["yaw_err_deg"]["mean"] is not None:
                        writer.add_scalar("eval/yaw_err_deg_mean", metrics["yaw_err_deg"]["mean"], global_step)
                    writer.add_scalar("eval/json_valid_rate", metrics["json_valid_rate"], global_step)
                    if stress_metrics is not None:
                        writer.add_scalar("eval_stress/pass_10px_5deg", stress_metrics["pass_10px_5deg"], global_step)
                        writer.add_scalar("eval_stress/pass_5px_3deg", stress_metrics["pass_5px_3deg"], global_step)
                        if stress_metrics["delta_err_px"]["mean"] is not None:
                            writer.add_scalar("eval_stress/delta_err_px_mean", stress_metrics["delta_err_px"]["mean"], global_step)

                    (ckpt_dir / "eval_metrics.json").write_text(
                        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf8"
                    )
                    (ckpt_dir / "eval_predictions.jsonl").write_text(
                        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in eval_records),
                        encoding="utf8",
                    )
                    with (out_dir / "metrics.jsonl").open("a", encoding="utf8") as mf:
                        mf.write(
                            json.dumps(
                                {"step": global_step, "epoch": epoch, "train_sec": round(train_sec, 1), **metrics},
                                allow_nan=False,
                            ) + "\n"
                        )

                    delta_mean = metrics["delta_err_px"]["mean"]
                    score = _rank_score(metrics, stress_metrics)
                    if score > best_score:
                        best_score = score
                        best_step = global_step
                        best_payload = {
                            "step": best_step,
                            "checkpoint": f"checkpoints/{ckpt_dir.name}",
                            "pass_10px_5deg": metrics["pass_10px_5deg"],
                            "pass_5px_3deg": metrics["pass_5px_3deg"],
                            "delta_err_px_mean": delta_mean,
                            "yaw_err_deg_mean": metrics["yaw_err_deg"]["mean"],
                        }
                        if stress_metrics is not None:
                            best_payload["stress_pass_10px_5deg"] = stress_metrics["pass_10px_5deg"]
                            best_payload["stress_pass_5px_3deg"] = stress_metrics["pass_5px_3deg"]
                            best_payload["stress_delta_err_px_mean"] = stress_metrics["delta_err_px"]["mean"]
                        best_ptr_path.write_text(
                            json.dumps(best_payload, indent=2, allow_nan=False) + "\n",
                            encoding="utf8",
                        )
                        print(f"Updated best pointer -> {ckpt_dir.name} (score={best_score})", flush=True)

                if world_size > 1:
                    dist.barrier()
                torch.cuda.reset_peak_memory_stats(device)
                t_interval = time.monotonic()

        skip_batches = 0
        epoch += 1

    if writer is not None:
        writer.close()
    del train_loader, eval_loader, stress_eval_loader
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
