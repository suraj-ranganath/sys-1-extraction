"""No model code or local tensor runtime needed to check FP8 layer selection."""

import pytest

from modal_quantize import plan


@pytest.mark.parametrize("method", ["block", "tensor", "mlp"])
def test_fused_layers_have_one_dtype(method):
    prefix = "model.language_model.layers.0."
    mlp = {prefix + "mlp." + k for k in ("gate_proj", "up_proj", "down_proj")}
    qkv = {prefix + "self_attn." + k for k in ("q_proj", "k_proj", "v_proj", "o_proj")}
    gdn = {prefix + "linear_attn." + k for k in ("in_proj_qkv", "in_proj_z")}
    output = {prefix + "linear_attn.out_proj"}
    keep = {
        prefix + "linear_attn.in_proj_a",
        prefix + "linear_attn.in_proj_b",
        prefix + "linear_attn.conv1d",
        prefix + "self_attn.k_norm",
        "model.visual.blocks.0.mlp.linear_fc1",
        "model.language_model.embed_tokens",
    }
    all_modules = mlp | qkv | gdn | output | keep
    selected, config = plan([m + ".weight" for m in all_modules], method)
    expected = mlp.copy()
    if method != "mlp":
        expected |= qkv | output
    if method == "block":
        expected |= gdn
        assert config["weight_block_size"] == [128, 128]
    else:
        assert "weight_block_size" not in config
    assert selected == {m + ".weight" for m in expected}
    assert set(config["modules_to_not_convert"]) == (all_modules - expected) | {"lm_head"}
    assert config["activation_scheme"] == "dynamic"
