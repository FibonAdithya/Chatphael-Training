import numpy as np
import torch
from typing import Any
import functools


def _get_layers(model: Any, layers_attr: str):
    """Resolve a dot-separated attribute path, e.g. 'model.layers'."""
    return functools.reduce(getattr, layers_attr.split("."), model)


def _get_norm_and_head(model: Any):
    """
    Return (norm_module, lm_head_module) for Qwen2.5 and GPT-style models.
    Tries model.model.norm + model.lm_head, then model.norm + model.lm_head.
    """
    lm_head = model.lm_head
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        return model.model.norm, lm_head
    return model.norm, lm_head


def collect_hidden_states(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    layers_attr: str = "model.layers",
) -> dict[int, np.ndarray]:
    """
    Run texts through model and collect hidden states at each transformer layer.
    layers_attr: dot-path to the layer list (e.g. 'model.layers' for Qwen2.5,
                 'layers' for toy models in tests).
    Returns: {layer_idx: np.ndarray [total_tokens, hidden_dim]}
    """
    buckets: dict[int, list[np.ndarray]] = {}
    hooks = []

    def make_hook(layer_idx: int):
        def hook(module, input, output):
            hs = output[0] if isinstance(output, tuple) else output
            arr = hs.detach().float().cpu().numpy()
            arr = arr.reshape(-1, arr.shape[-1])
            buckets.setdefault(layer_idx, []).append(arr)
        return hook

    layers = _get_layers(model, layers_attr)
    for i, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(make_hook(i)))

    try:
        with torch.no_grad():
            for text in texts:
                enc = tokenizer(text, return_tensors="pt")
                model(**{k: v.to(model.device) for k, v in enc.items()})
    finally:
        for h in hooks:
            h.remove()

    return {idx: np.concatenate(arrs, axis=0) for idx, arrs in buckets.items()}


class LogitLensAnalyzer:
    def __init__(self, model: Any, tokenizer: Any, layers_attr: str = "model.layers"):
        self.model = model
        self.tokenizer = tokenizer
        self.layers_attr = layers_attr

    def run(self, text: str) -> dict[int | str, list[int]]:
        hidden_states: dict[int, torch.Tensor] = {}
        hooks = []

        def make_hook(layer_idx: int):
            def hook(module, input, output):
                hs = output[0] if isinstance(output, tuple) else output
                hidden_states[layer_idx] = hs.detach().float()
            return hook

        layers = _get_layers(self.model, self.layers_attr)
        for i, layer in enumerate(layers):
            hooks.append(layer.register_forward_hook(make_hook(i)))

        enc = self.tokenizer(text, return_tensors="pt")
        input_ids = enc["input_ids"].to(self.model.device)

        try:
            with torch.no_grad():
                self.model(**{k: v.to(self.model.device) for k, v in enc.items()})
        finally:
            for h in hooks:
                h.remove()

        norm, lm_head = _get_norm_and_head(self.model)

        results: dict[int | str, list[int]] = {"input_ids": input_ids[0].cpu().tolist()}
        for layer_idx, hs in hidden_states.items():
            logits = lm_head(norm(hs.to(self.model.device)))
            preds = logits.argmax(dim=-1)[0].cpu().tolist()
            results[layer_idx] = preds

        return results
