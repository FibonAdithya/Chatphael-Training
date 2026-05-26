import torch


def _parse_layer_and_module(name: str) -> tuple[int, str] | None:
    """
    Parse layer index and module name from a PEFT parameter name.
    e.g. 'base_model.model.model.layers.5.self_attn.q_proj' → (5, 'q_proj')
    Returns None if 'layers' not found in the name.
    """
    parts = name.split(".")
    try:
        idx = parts.index("layers")
        layer_idx = int(parts[idx + 1])
        module_name = parts[-1]
        return layer_idx, module_name
    except (ValueError, IndexError):
        return None


def _extract_from_model(model) -> dict[int, dict[str, float]]:
    """
    Extract LoRA delta weights and compute per-layer Frobenius norms.
    Walks model.named_modules(), finds LoRA A/B matrices, and computes delta_W = B @ A.
    """
    norms: dict[int, dict[str, float]] = {}
    for name, module in model.named_modules():
        if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
            continue
        parsed = _parse_layer_and_module(name)
        if parsed is None:
            continue
        layer_idx, module_name = parsed
        A = module.lora_A["default"].weight.data.float()  # [r, in_features]
        B = module.lora_B["default"].weight.data.float()  # [out_features, r]
        delta_W = B @ A                                    # [out_features, in_features]
        norm = torch.norm(delta_W, p="fro").item()
        norms.setdefault(layer_idx, {})[module_name] = norm
    return norms


# Wrap so tests can access the inner function directly via __wrapped__
extract_adapter_norms = _extract_from_model
extract_adapter_norms.__wrapped__ = _extract_from_model


def load_and_extract(
    adapter_path: str,
    base_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
) -> dict[int, dict[str, float]]:
    """
    Load PEFT adapter from disk and return per-layer delta norms.
    Runs on CPU to avoid needing a GPU for analysis.
    """
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    return extract_adapter_norms(model)
