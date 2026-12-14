import pytest

pytest.importorskip("modal")
from modal_stage import extraction_template


def test_template_only_changes_thinking_default():
    test = "enable_thinking is defined and enable_thinking is false"
    original = "foo{% if " + test + " %}direct{% else %}think{% endif %}bar"
    patched = extraction_template(original)
    assert patched == (
        "foo{% if enable_thinking is not defined or enable_thinking is false %}"
        "direct{% else %}think{% endif %}bar"
    )
    for invalid in (patched, original + original, ""):
        with pytest.raises(ValueError, match="Unknown template"):
            extraction_template(invalid)


def test_fp8_must_match_local_conversion(tmp_path):
    import json

    from modal_stage import precision_note, provenance

    source = tmp_path / "source"
    source.mkdir()
    (source / "trial.json").write_text(json.dumps({"run": "source", "model": "test"}))
    out = tmp_path / "export"
    out.mkdir()
    conversion = {
        "run": "export",
        "source": "source",
        "method": "block",
        "bytes": 23,
        "matrices": 1,
    }
    (out / "conversion.json").write_text(json.dumps(conversion))
    trial, conv = provenance(out)
    assert trial["model"] == "test" and conv == conversion
    idx = {"metadata": {"total_size": 23}, "weight_map": {"x.weight_scale_inv": "a"}}
    quant = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
    assert "128×128" in precision_note(conv, quant, idx)
    assert precision_note(None, {}, idx) == "BF16"
    with pytest.raises(ValueError):
        precision_note(None, quant, idx)
    with pytest.raises(ValueError):
        precision_note({**conv, "bytes": 43}, quant, idx)
    with pytest.raises(ValueError):
        precision_note({**conv, "method": "tensor"}, quant, idx)
    (out / "conversion.json").write_text(json.dumps({**conversion, "source": "../source"}))
    with pytest.raises(ValueError):
        provenance(out)


def test_shard_index_and_length(tmp_path):
    import json

    from modal_stage import verify_shards

    filename = "weights.safetensors"
    manifest = {"metadata": {"total_size": 3}, "weight_map": {"a": filename}}
    header = json.dumps({"a": {"data_offsets": [0, 3]}}).encode()
    payload = len(header).to_bytes(8, "little") + header + b"abc"
    p = tmp_path / filename
    p.write_bytes(payload)
    assert verify_shards(tmp_path, manifest) == {filename}
    p.write_bytes(payload[:-1])
    with pytest.raises(ValueError, match="Incomplete"):
        verify_shards(tmp_path, manifest)
    manifest["weight_map"] = {"other": filename}
    with pytest.raises(ValueError, match="tensor names"):
        verify_shards(tmp_path, manifest)
