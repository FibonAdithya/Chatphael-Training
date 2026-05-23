import torch
import pytest
from unittest.mock import MagicMock, patch
from analysis.lora_delta import extract_adapter_norms, _parse_layer_and_module


def test_parse_layer_and_module_valid():
    name = "base_model.model.model.layers.5.self_attn.q_proj"
    layer_idx, module = _parse_layer_and_module(name)
    assert layer_idx == 5
    assert module == "q_proj"


def test_parse_layer_and_module_no_layers_returns_none():
    name = "model.embed_tokens"
    result = _parse_layer_and_module(name)
    assert result is None


def test_extract_adapter_norms_structure():
    # Build a fake PEFT model with two LoRA modules
    fake_model = MagicMock()

    # Two fake LoRA modules at layers 0 and 1, q_proj and v_proj
    lora_q0 = MagicMock()
    lora_q0.lora_A = {"default": MagicMock(weight=torch.ones(4, 8))}
    lora_q0.lora_B = {"default": MagicMock(weight=torch.ones(8, 4))}

    lora_v0 = MagicMock()
    lora_v0.lora_A = {"default": MagicMock(weight=torch.ones(4, 8))}
    lora_v0.lora_B = {"default": MagicMock(weight=torch.ones(8, 4))}

    named_modules = [
        ("base_model.model.model.layers.0.self_attn.q_proj", lora_q0),
        ("base_model.model.model.layers.0.self_attn.v_proj", lora_v0),
    ]
    fake_model.named_modules.return_value = iter(named_modules)

    norms = extract_adapter_norms.__wrapped__(fake_model)
    assert 0 in norms
    assert "q_proj" in norms[0]
    assert "v_proj" in norms[0]
    assert norms[0]["q_proj"] > 0


def test_extract_adapter_norms_ignores_non_lora_modules():
    fake_model = MagicMock()
    plain_module = MagicMock(spec=[])  # no lora_A or lora_B
    fake_model.named_modules.return_value = iter([
        ("model.embed_tokens", plain_module)
    ])
    norms = extract_adapter_norms.__wrapped__(fake_model)
    assert norms == {}
