"""Shared local 2B Box model loading and generation."""
from copy import deepcopy
import os
from pathlib import Path

from huggingface_hub import try_to_load_from_cache
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, StaticCache
from transformers.cache_utils import LinearAttentionLayer

from box_task import DEFAULT_MODEL_ID


def _project_model_cache(model_id: str) -> Path | None:
    if model_id != DEFAULT_MODEL_ID or {"HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"}.intersection(os.environ):
        return None
    cache = Path(__file__).resolve().parents[1] / ".cache/huggingface/hub"
    config = try_to_load_from_cache(model_id, "config.json", cache_dir=cache)
    return cache if isinstance(config, str) else None


def load_inference_model(model_id: str, lora_dir: Path | None, device: torch.device):
    if lora_dir is not None and not lora_dir.is_dir():
        raise FileNotFoundError(f"LoRA directory not found: {lora_dir}")
    processor = AutoProcessor.from_pretrained(lora_dir or model_id)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    cache_dir = _project_model_cache(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        cache_dir=cache_dir,
        local_files_only=cache_dir is not None,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="sdpa",
    )
    if lora_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(lora_dir)).merge_and_unload()
    return model.eval().to(device), processor


def set_use_cache(model, enabled: bool) -> None:
    cfg = model.config
    cfg.use_cache = enabled
    if getattr(cfg, "text_config", None) is not None:
        cfg.text_config.use_cache = enabled


def resolve_eos_ids(processor) -> list[int]:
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
        raise RuntimeError("Could not resolve valid EOS token IDs.")
    return eos_ids


class _DecodeGraph:
    """One CUDA graph for single-token Qwen3.5 decoding, not image prefill."""

    def __init__(self, model, capacity, past, position):
        self.capacity = capacity
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.position = torch.empty_like(position)
        self.token = position.new_zeros((1, 1))
        self.load(past, position)

        def step():
            result = model(
                input_ids=self.token, position_ids=self.position, past_key_values=self.cache,
                use_cache=True, logits_to_keep=1, return_dict=True,
            )
            self.position.add_(1)
            return result.logits[:, -1].float()

        with torch.cuda.device(position.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                step()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.logits = step()

    def load(self, past, position):
        # Replay needs stable tensor addresses, but the contents must come from this frame only.
        self.position.copy_(position)
        self.cache.reset()
        for i, layer in enumerate(past.layers):
            if isinstance(layer, LinearAttentionLayer):
                self.cache.update_conv_state(layer.conv_states, i)
                self.cache.update_recurrent_state(layer.recurrent_states, i)
            else:
                self.cache.update(layer.keys, layer.values, i)

    def __call__(self, token):
        self.token.copy_(token)
        self.graph.replay()
        return self.logits


class FrameGenerator:
    """One per merged model, used serially. Never cache the image or a previous answer."""

    def __init__(self, model, processor, *, prefix_cache: bool, cuda_graph: bool = False):
        self.model = model
        self.eos_ids = resolve_eos_ids(processor)
        self.pad_id = processor.tokenizer.pad_token_id
        self.prefix_cache = prefix_cache
        self.cuda_graph = cuda_graph
        self._graph = None
        self._prefix_ids = None
        self._snapshot = None
        set_use_cache(model, True)

    def _frame_cache(self, inputs):
        ids = inputs["input_ids"]
        starts = (ids == self.model.config.vision_start_token_id).nonzero()
        if len(starts) != len(ids) or not (starts[:, 1] == starts[0, 1]).all():
            raise ValueError("Prefix caching requires a text prompt followed by one image")
        end = starts[0, 1].item()
        prefix = ids[:1, :end]
        if (not end or not inputs["attention_mask"][:, :end].all()
                or not torch.equal(ids[:, :end], prefix.expand(len(ids), -1))):
            raise ValueError("Prefix caching requires an identical unpadded text prefix in each batch")

        backbone = self.model.model
        if self._snapshot is None or not torch.equal(prefix, self._prefix_ids):
            cache = backbone(input_ids=prefix, use_cache=True, return_dict=True).past_key_values
            if cache is None or cache.get_seq_length() != end:
                raise RuntimeError("Qwen did not return a complete text prefix cache")
            self._prefix_ids = prefix.clone()
            self._snapshot = cache

        # DeltaNet mutates its convolution and recurrent states in place. Cropping
        # the attention KV after decoding would not restore these states.
        past = deepcopy(self._snapshot)
        if len(ids) > 1:
            past.reorder_cache(ids.new_zeros(len(ids)))
        # A nonempty cache otherwise makes Qwen reuse the last frame's M-RoPE offset.
        backbone.rope_deltas = None
        return past

    def _graph_greedy(self, model, input_ids, logits_processor, stopping_criteria, generation_config, **kwargs):
        # generate() has already built full M-RoPE positions and the greedy decoding rules.
        remaining = input_ids.shape[1] - kwargs["past_key_values"].get_seq_length()
        prompt = model.prepare_inputs_for_generation(
            input_ids, next_sequence_length=remaining, is_first_iteration=True, **kwargs,
        )
        prefill = model(**prompt, return_dict=True)
        position = kwargs["position_ids"][..., -1:] + 1
        if self._graph is None or self._graph.capacity < generation_config.max_length:
            self._graph = _DecodeGraph(model, generation_config.max_length, prefill.past_key_values, position)
        self._graph.load(prefill.past_key_values, position)
        logits = prefill.logits[:, -1].float()
        while True:
            token = logits_processor(input_ids, logits).argmax(dim=-1, keepdim=True)
            input_ids = torch.cat((input_ids, token), dim=1)
            if stopping_criteria(input_ids, None).item():
                return input_ids
            logits = self._graph(token)

    @torch.inference_mode()
    def generate(self, inputs, max_new_tokens: int):
        ids = inputs["input_ids"]
        if self.cuda_graph and (not ids.is_cuda or len(ids) != 1 or not inputs["attention_mask"].all()):
            raise ValueError("CUDA graph decoding requires one unpadded frame on CUDA")
        # Transformers slices the cached tokens after computing full image positions.
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
            gen_ids = self.model.generate(
                **inputs,
                past_key_values=self._frame_cache(inputs) if self.prefix_cache else None,
                custom_generate=self._graph_greedy if self.cuda_graph and max_new_tokens > 1 else None,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=self.eos_ids,
                pad_token_id=self.pad_id,
            )
        return gen_ids[:, ids.shape[1]:]
