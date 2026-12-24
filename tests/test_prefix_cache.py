from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from qwen_inference import FrameGenerator


def small_model():
    config = Qwen3_5Config(
        text_config=dict(
            vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
            layer_types=["linear_attention", "full_attention"],
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 1.0,
                             "mrope_section": [4, 2, 2]},
        ),
        vision_config=dict(
            depth=1, hidden_size=32, intermediate_size=64, num_heads=4, patch_size=2,
            temporal_patch_size=1, spatial_merge_size=2, out_hidden_size=32, num_position_embeddings=64,
        ),
        image_token_id=120, vision_start_token_id=119, vision_end_token_id=121, video_token_id=122,
    )
    return Qwen3_5ForConditionalGeneration(config).eval()


def frame(batch, grid, first_token=1):
    ids = torch.tensor([[first_token, *range(2, 10), 119, *([120] * (grid * grid // 4)), 121, 15, 16]] * batch)
    return dict(
        input_ids=ids, attention_mask=torch.ones_like(ids), mm_token_type_ids=(ids == 120).int(),
        image_grid_thw=torch.tensor([[1, grid, grid]] * batch), pixel_values=torch.randn(grid * grid * batch, 12),
    )


@pytest.fixture
def processor():
    return SimpleNamespace(tokenizer=SimpleNamespace(
        eos_token_id=127, pad_token_id=0, convert_tokens_to_ids=lambda token: 127,
    ))


def test_hybrid_prefix_isolated_across_frames_grids_batches_and_prompts(processor):
    torch.manual_seed(42)
    model = small_model()
    plain = FrameGenerator(model, processor, prefix_cache=False)
    cached = FrameGenerator(model, processor, prefix_cache=True)
    first = frame(1, 2)
    frames = [first, frame(2, 4), first, frame(1, 2, first_token=42)]
    logits = []
    model.register_forward_hook(lambda _, args, result: logits.append(result.logits.clone()))
    expected = [plain.generate(inputs, 3) for inputs in frames]
    expected_logits = logits.copy()
    logits.clear()

    lengths = []
    model.model.language_model.register_forward_pre_hook(
        lambda _, args, kwargs: lengths.append(kwargs["inputs_embeds"].shape[1]), with_kwargs=True,
    )
    for inputs, reference in zip(frames, expected):
        assert torch.equal(cached.generate(inputs, 3), reference)
    torch.testing.assert_close(logits, expected_logits, atol=1e-6, rtol=1e-5)
    # Only the first request and the changed prompt prefill the nine text tokens.
    assert [n for n in lengths if n > 1] == [9, 5, 8, 5, 9, 5]

    mixed = frame(2, 2)
    mixed["input_ids"][1, 0] = 42
    with pytest.raises(ValueError, match="identical unpadded"):
        cached.generate(mixed, 3)
    extra_image = frame(2, 2)
    extra_image["input_ids"][1, -1] = model.config.vision_start_token_id
    with pytest.raises(ValueError, match="one image"):
        cached.generate(extra_image, 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA graph replay")
@pytest.mark.parametrize("prefix_cache", [False, True])
def test_cuda_graph_matches_greedy_across_frames_and_stops_at_eos(processor, prefix_cache):
    torch.manual_seed(42)
    model = small_model().to("cuda", dtype=torch.bfloat16)
    plain = FrameGenerator(model, processor, prefix_cache=prefix_cache)
    graph = FrameGenerator(model, processor, prefix_cache=prefix_cache, cuda_graph=True)
    first = frame(1, 2)
    for data in (first, frame(1, 6), frame(1, 4, first_token=42), first):
        inputs = {k: v.cuda() for k, v in data.items()}
        reference = plain.generate(inputs, 8)
        torch.testing.assert_close(graph.generate(inputs, 8), reference)

    graph.eos_ids = [reference[0, 1].item()]
    stopped = graph.generate(inputs, 8)
    torch.testing.assert_close(stopped, reference[:, :2])
