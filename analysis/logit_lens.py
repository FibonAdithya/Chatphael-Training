import numpy as np
import torch
from typing import Any


def collect_hidden_states(
    model: Any,
    tokenizer: Any,
    texts: list[str],
) -> dict[int, np.ndarray]:
    """
    Run texts through model and collect hidden states at each transformer layer.

    Expects model.layers to be the list of transformer blocks whose forward
    returns (hidden_states, ...) or just hidden_states as a tensor.

    Returns: {layer_idx: np.ndarray [total_tokens, hidden_dim]}
    """
    buckets: dict[int, list[np.ndarray]] = {}
    hooks = []

    def make_hook(layer_idx: int):
        def hook(module, input, output):
            # output may be a tuple; first element is always hidden states
            hs = output[0] if isinstance(output, tuple) else output
            arr = hs.detach().float().cpu().numpy()  # [batch, seq, dim]
            # Flatten batch × seq into tokens
            arr = arr.reshape(-1, arr.shape[-1])
            buckets.setdefault(layer_idx, []).append(arr)
        return hook

    for i, layer in enumerate(model.layers):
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
    """
    Project each layer's hidden state through the final LN + lm_head
    to read off the model's "best guess" at each layer.
    """

    def __init__(self, model: Any, tokenizer: Any):
        self.model = model
        self.tokenizer = tokenizer

    def run(self, text: str) -> dict[int | str, list[int]]:
        """
        Run logit lens on a single text.
        Returns {layer_idx: [token_id, ...], 'input_ids': [token_id, ...]}
        """
        hidden_states: dict[int, torch.Tensor] = {}
        hooks = []

        def make_hook(layer_idx: int):
            def hook(module, input, output):
                hs = output[0] if isinstance(output, tuple) else output
                hidden_states[layer_idx] = hs.detach().float()
            return hook

        for i, layer in enumerate(self.model.layers):
            hooks.append(layer.register_forward_hook(make_hook(i)))

        enc = self.tokenizer(text, return_tensors="pt")
        input_ids = enc["input_ids"].to(self.model.device)

        try:
            with torch.no_grad():
                self.model(input_ids)
        finally:
            for h in hooks:
                h.remove()

        ln = self.model.norm
        lm_head = self.model.lm_head

        results: dict = {"input_ids": input_ids[0].cpu().tolist()}
        for layer_idx, hs in hidden_states.items():
            logits = lm_head(ln(hs.to(self.model.device)))        # [1, seq, vocab]
            preds = logits.argmax(dim=-1)[0].cpu().tolist()
            results[layer_idx] = preds

        return results
