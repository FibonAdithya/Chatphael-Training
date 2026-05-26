# LoRA + Logit Lens + CKA Interpretability Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a suite of interpretability tools that reveal how LoRA fine-tuning on Raphael's 102 quotes changes Qwen2.5-0.5B-Instruct's internal representations, producing three visual artefacts: LoRA delta norms per layer, logit lens heatmaps (base vs fine-tuned), and a CKA similarity matrix across layers.

**Architecture:** Three standalone analysis modules (`lora_delta`, `logit_lens`, `cka`) share a common hidden-state hook in `logit_lens.py`. A thin `visualize.py` handles all plotting. `run_analysis.py` is the CLI entry point. A Colab notebook ties training + analysis together. The existing `model_training.py` already saves `friend_quotes_model_qwen/lora_adapter/` (unmerged) and `friend_quotes_model_qwen/merged/` — analysis uses the **unmerged** adapter path so LoRA A/B matrices are accessible.

**Tech Stack:** Python 3.10+, PyTorch ≥2.0, transformers ≥4.35, PEFT ≥0.6, numpy, matplotlib, seaborn, pytest

---

## File Map

| Action | Path | Responsibility |
|--------|------|----------------|
| Create | `analysis/__init__.py` | empty package marker |
| Create | `analysis/cka.py` | linear CKA math + layer-pair matrix computation |
| Create | `analysis/logit_lens.py` | forward hooks + hidden-state collection + per-layer logit projection |
| Create | `analysis/lora_delta.py` | load PEFT adapter, compute per-layer ΔW Frobenius norms |
| Create | `analysis/visualize.py` | matplotlib/seaborn plots for all three analyses |
| Create | `analysis/run_analysis.py` | CLI: loads models, runs all analyses, saves PNGs |
| Create | `analysis/interpretability_colab.ipynb` | Colab notebook: install deps → train → analyze → show plots |
| Create | `tests/analysis/__init__.py` | empty |
| Create | `tests/analysis/test_cka.py` | unit tests for CKA math |
| Create | `tests/analysis/test_logit_lens.py` | unit tests for hook infrastructure |
| Create | `tests/analysis/test_lora_delta.py` | unit tests for norm extraction |

---

### Task 1: CKA module

CKA is pure numpy — no model required. Implement and test this first so later tasks can build on a verified foundation.

**Files:**
- Create: `analysis/__init__.py`
- Create: `analysis/cka.py`
- Create: `tests/analysis/__init__.py`
- Create: `tests/analysis/test_cka.py`

- [ ] **Step 1: Create empty package files**

```bash
touch analysis/__init__.py tests/analysis/__init__.py
```

- [ ] **Step 2: Write the failing tests**

Create `tests/analysis/test_cka.py`:

```python
import numpy as np
import pytest
from analysis.cka import linear_cka, compute_layer_cka_matrix_from_states


def test_identical_representations_give_cka_one():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 32))
    assert linear_cka(X, X) == pytest.approx(1.0, abs=1e-6)


def test_orthogonal_representations_give_cka_zero():
    # Two matrices whose column spaces are orthogonal → CKA near 0
    n = 50
    X = np.zeros((n, 4))
    X[:, 0] = 1.0
    Y = np.zeros((n, 4))
    Y[:, 1] = 1.0
    # After mean-centering both become zeros → denominator 0 → returns 0.0
    assert linear_cka(X, Y) == pytest.approx(0.0, abs=1e-6)


def test_linear_transform_preserves_cka():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((50, 8))
    M = rng.standard_normal((8, 8))
    Y = X @ M  # linear transform of X
    # CKA is invariant to invertible linear transforms
    assert linear_cka(X, Y) == pytest.approx(1.0, abs=1e-4)


def test_cka_matrix_shape():
    rng = np.random.default_rng(2)
    # 4 layers, each with 20 tokens, hidden_dim=16
    base_states = {i: rng.standard_normal((20, 16)) for i in range(4)}
    ft_states   = {i: rng.standard_normal((20, 16)) for i in range(4)}
    mat = compute_layer_cka_matrix_from_states(base_states, ft_states)
    assert mat.shape == (4, 4)


def test_cka_matrix_diagonal_close_to_one_when_identical():
    rng = np.random.default_rng(3)
    states = {i: rng.standard_normal((20, 16)) for i in range(4)}
    mat = compute_layer_cka_matrix_from_states(states, states)
    np.testing.assert_allclose(np.diag(mat), 1.0, atol=1e-5)
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
cd /home/fibonadi/Projects/ChatPhael && python -m pytest tests/analysis/test_cka.py -v
```

Expected: `ModuleNotFoundError: No module named 'analysis'`

- [ ] **Step 4: Implement `analysis/cka.py`**

```python
import numpy as np


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Linear CKA between representation matrices X and Y.
    X, Y: [n_samples, d] — rows are samples, columns are features.
    Returns scalar in [0, 1].
    """
    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)

    XtX = X.T @ X
    YtY = Y.T @ Y
    XtY = X.T @ Y

    numerator = float(np.linalg.norm(XtY, 'fro') ** 2)
    denominator = float(np.linalg.norm(XtX, 'fro') * np.linalg.norm(YtY, 'fro'))

    if denominator < 1e-10:
        return 0.0
    return numerator / denominator


def compute_layer_cka_matrix_from_states(
    base_states: dict,
    ft_states: dict,
) -> np.ndarray:
    """
    Compute CKA between all (base_layer_i, ft_layer_j) pairs.

    base_states, ft_states: {layer_idx: np.ndarray [n_tokens, hidden_dim]}
    Returns: np.ndarray [n_layers, n_layers], entry [i,j] = CKA(base[i], ft[j])
    """
    n_layers = len(base_states)
    matrix = np.zeros((n_layers, n_layers))
    for i in range(n_layers):
        for j in range(n_layers):
            matrix[i, j] = linear_cka(base_states[i], ft_states[j])
    return matrix
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
python -m pytest tests/analysis/test_cka.py -v
```

Expected: 5 PASSED

- [ ] **Step 6: Commit**

```bash
git add analysis/__init__.py analysis/cka.py tests/analysis/__init__.py tests/analysis/test_cka.py
git commit -m "feat(analysis): add linear CKA module with tests"
```

---

### Task 2: Hidden-state hook infrastructure + logit lens

This module captures layer hidden states (used by both logit lens and CKA) and implements the logit lens projection.

**Files:**
- Create: `analysis/logit_lens.py`
- Create: `tests/analysis/test_logit_lens.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/analysis/test_logit_lens.py`:

```python
import torch
import torch.nn as nn
import pytest
from analysis.logit_lens import collect_hidden_states, LogitLensAnalyzer


class _TinyModel(nn.Module):
    """Minimal transformer-like model for testing hooks."""

    def __init__(self, hidden=16, vocab=32, n_layers=3):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self._n_layers = n_layers

    def forward(self, input_ids, **_):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = torch.relu(layer(x))
        return self.lm_head(self.norm(x))

    @property
    def device(self):
        return next(self.parameters()).device


def _make_model_tokenizer():
    model = _TinyModel()
    model.eval()

    class _FakeTok:
        def __call__(self, text, return_tensors="pt"):
            ids = torch.tensor([[ord(c) % 32 for c in text[:5]]])
            return {"input_ids": ids}

    return model, _FakeTok()


def test_collect_hidden_states_returns_one_entry_per_layer():
    model, tok = _make_model_tokenizer()
    states = collect_hidden_states(model, tok, ["hello"])
    assert set(states.keys()) == {0, 1, 2}


def test_collect_hidden_states_shape():
    model, tok = _make_model_tokenizer()
    states = collect_hidden_states(model, tok, ["hi"])
    for layer_idx, arr in states.items():
        assert arr.ndim == 2  # [n_tokens, hidden_dim]
        assert arr.shape[1] == 16


def test_logit_lens_returns_predictions_per_layer():
    model, tok = _make_model_tokenizer()
    analyzer = LogitLensAnalyzer(model, tok)
    result = analyzer.run("hello")
    assert "input_ids" in result
    for key in [0, 1, 2]:
        assert key in result
        assert len(result[key]) == len(result["input_ids"])
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/analysis/test_logit_lens.py -v
```

Expected: `ModuleNotFoundError: No module named 'analysis.logit_lens'`

- [ ] **Step 3: Implement `analysis/logit_lens.py`**

```python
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
                input_ids = enc["input_ids"].to(model.device)
                model(input_ids)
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

    def run(self, text: str) -> dict:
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
            logits = lm_head(ln(hs))        # [1, seq, vocab]
            preds = logits.argmax(dim=-1)[0].cpu().tolist()
            results[layer_idx] = preds

        return results
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/analysis/test_logit_lens.py -v
```

Expected: 3 PASSED

- [ ] **Step 5: Commit**

```bash
git add analysis/logit_lens.py tests/analysis/test_logit_lens.py
git commit -m "feat(analysis): add hidden-state hook infrastructure and logit lens analyzer"
```

---

### Task 3: LoRA delta module

Extract A/B matrices from a saved PEFT adapter and compute per-layer Frobenius norms.

**Files:**
- Create: `analysis/lora_delta.py`
- Create: `tests/analysis/test_lora_delta.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/analysis/test_lora_delta.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/analysis/test_lora_delta.py -v
```

Expected: `ModuleNotFoundError: No module named 'analysis.lora_delta'`

- [ ] **Step 3: Implement `analysis/lora_delta.py`**

```python
import functools
import torch
import numpy as np
from pathlib import Path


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


@functools.wraps(lambda model: None)
def _extract_from_model(model) -> dict[int, dict[str, float]]:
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/analysis/test_lora_delta.py -v
```

Expected: 4 PASSED

- [ ] **Step 5: Commit**

```bash
git add analysis/lora_delta.py tests/analysis/test_lora_delta.py
git commit -m "feat(analysis): add LoRA delta norm extractor with tests"
```

---

### Task 4: Visualization module

Plotting functions for all three analyses. No unit tests — verified visually via `run_analysis.py` in Task 5.

**Files:**
- Create: `analysis/visualize.py`

- [ ] **Step 1: Implement `analysis/visualize.py`**

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from pathlib import Path


def plot_adapter_norms(
    norms: dict[int, dict[str, float]],
    save_path: str | None = None,
) -> plt.Figure:
    """
    Heatmap: rows = modules (q_proj, v_proj), cols = layer index.
    Cell value = Frobenius norm of LoRA delta W.
    """
    layers = sorted(norms.keys())
    modules = sorted({m for layer_norms in norms.values() for m in layer_norms})

    data = np.array([
        [norms.get(layer, {}).get(mod, 0.0) for layer in layers]
        for mod in modules
    ])

    fig, ax = plt.subplots(figsize=(max(8, len(layers) // 2), 3))
    sns.heatmap(
        data, ax=ax,
        xticklabels=layers, yticklabels=modules,
        cmap="YlOrRd", annot=True, fmt=".2f",
        linewidths=0.5,
    )
    ax.set_title("LoRA Δ W Frobenius Norm per Layer / Module")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Module")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_logit_lens(
    results: dict,
    tokenizer,
    title: str = "Logit Lens",
    save_path: str | None = None,
) -> plt.Figure:
    """
    Heatmap: rows = layers (0 = top), cols = token positions.
    Each cell shows the top-1 predicted token at that layer × position.
    Cells that match the final layer prediction are highlighted green.
    """
    input_ids = results["input_ids"]
    layer_keys = sorted(k for k in results if k != "input_ids")
    n_layers = len(layer_keys)
    n_tokens = len(input_ids)

    final_preds = results[layer_keys[-1]]

    # Build label matrix
    labels = []
    match_mask = np.zeros((n_layers, n_tokens), dtype=bool)
    for row, layer in enumerate(layer_keys):
        row_preds = results[layer]
        row_labels = [tokenizer.decode([t]).replace(" ", "▁") for t in row_preds]
        labels.append(row_labels)
        for col, pred in enumerate(row_preds):
            match_mask[row, col] = (pred == final_preds[col])

    token_labels = [tokenizer.decode([t]).replace(" ", "▁") for t in input_ids]

    fig, ax = plt.subplots(figsize=(max(6, n_tokens * 0.8), max(4, n_layers * 0.4)))

    # Background: green where prediction matches final layer, light grey otherwise
    bg = match_mask.astype(float)
    ax.imshow(bg, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1, alpha=0.4)

    for row in range(n_layers):
        for col in range(n_tokens):
            ax.text(col, row, labels[row][col], ha="center", va="center", fontsize=7)

    ax.set_xticks(range(n_tokens))
    ax.set_xticklabels(token_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n_layers))
    ax.set_yticklabels([f"L{l}" for l in layer_keys], fontsize=8)
    ax.set_title(title)
    ax.set_xlabel("Input token")
    ax.set_ylabel("Layer")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_cka_matrix(
    matrix: np.ndarray,
    title: str = "CKA: Base vs Fine-tuned (layer i × layer j)",
    save_path: str | None = None,
) -> plt.Figure:
    """Full NxN CKA heatmap — base layer i (rows) vs fine-tuned layer j (cols)."""
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        matrix, ax=ax,
        cmap="viridis", vmin=0, vmax=1,
        xticklabels=[f"FT L{i}" for i in range(matrix.shape[1])],
        yticklabels=[f"Base L{i}" for i in range(matrix.shape[0])],
        annot=matrix.shape[0] <= 12,
        fmt=".2f",
        linewidths=0.2,
    )
    ax.set_title(title)
    ax.set_xlabel("Fine-tuned layer")
    ax.set_ylabel("Base layer")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_cka_diagonal(
    matrix: np.ndarray,
    save_path: str | None = None,
) -> plt.Figure:
    """Line plot of CKA[i,i] — per-layer representation similarity."""
    diag = np.diag(matrix)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(len(diag)), diag, marker="o", linewidth=2, color="steelblue")
    ax.axhline(1.0, linestyle="--", color="grey", linewidth=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Layer")
    ax.set_ylabel("CKA similarity")
    ax.set_title("Per-layer CKA: Base vs Fine-tuned (diagonal)")
    ax.set_xticks(range(len(diag)))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
```

- [ ] **Step 2: Commit**

```bash
git add analysis/visualize.py
git commit -m "feat(analysis): add visualization module for LoRA norms, logit lens, CKA"
```

---

### Task 5: Run-analysis CLI

Tie everything together into a single script that loads base + fine-tuned models, runs all three analyses, and saves PNG figures.

**Files:**
- Create: `analysis/run_analysis.py`

- [ ] **Step 1: Implement `analysis/run_analysis.py`**

```python
"""
Run all three interpretability analyses on a trained LoRA checkpoint.

Usage (after training):
    python -m analysis.run_analysis \
        --adapter  friend_quotes_model_qwen/lora_adapter \
        --quotes   quotes.txt \
        --out      analysis/figures

Outputs (saved to --out/):
    lora_norms.png        LoRA delta Frobenius norms per layer
    logit_lens_base.png   Logit lens on base model
    logit_lens_ft.png     Logit lens on fine-tuned model
    cka_matrix.png        Full NxN CKA heatmap
    cka_diagonal.png      Per-layer CKA line plot
"""
import argparse
import torch
from pathlib import Path

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def _load_base_model(device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float32,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    return model, tok


def _load_ft_model(adapter_path: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float32,
        device_map=device,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    return model, tok


def _sample_quotes(quotes_file: str, n: int = 20) -> list[str]:
    import random
    with open(quotes_file) as f:
        quotes = [l.strip() for l in f if l.strip()]
    random.seed(42)
    return random.sample(quotes, min(n, len(quotes)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="Path to saved LoRA adapter directory")
    parser.add_argument("--quotes", default="quotes.txt")
    parser.add_argument("--out", default="analysis/figures")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--logit-lens-quote", default=None,
                        help="Specific quote to run logit lens on (default: first sampled quote)")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from analysis.lora_delta import load_and_extract
    from analysis.logit_lens import LogitLensAnalyzer, collect_hidden_states
    from analysis.cka import compute_layer_cka_matrix_from_states
    from analysis import visualize

    print("Loading models...")
    base_model, base_tok = _load_base_model(args.device)
    ft_model, ft_tok = _load_ft_model(args.adapter, args.device)

    quotes = _sample_quotes(args.quotes)
    lens_quote = args.logit_lens_quote or quotes[0]

    # --- 1. LoRA delta norms ---
    print("Computing LoRA delta norms...")
    norms = load_and_extract(args.adapter)
    fig = visualize.plot_adapter_norms(norms, save_path=str(out_dir / "lora_norms.png"))
    print(f"  Saved {out_dir / 'lora_norms.png'}")

    # --- 2. Logit lens ---
    print(f"Running logit lens on: '{lens_quote[:60]}...'")
    base_analyzer = LogitLensAnalyzer(base_model, base_tok)
    ft_analyzer = LogitLensAnalyzer(ft_model, ft_tok)

    base_lens = base_analyzer.run(lens_quote)
    ft_lens = ft_analyzer.run(lens_quote)

    visualize.plot_logit_lens(
        base_lens, base_tok,
        title=f"Logit Lens — Base Model",
        save_path=str(out_dir / "logit_lens_base.png"),
    )
    visualize.plot_logit_lens(
        ft_lens, ft_tok,
        title=f"Logit Lens — Fine-tuned Model",
        save_path=str(out_dir / "logit_lens_ft.png"),
    )
    print(f"  Saved logit_lens_{{base,ft}}.png")

    # --- 3. CKA ---
    print("Computing CKA matrix (this may take a few minutes on CPU)...")
    base_states = collect_hidden_states(base_model, base_tok, quotes)
    ft_states   = collect_hidden_states(ft_model, ft_tok, quotes)

    cka_mat = compute_layer_cka_matrix_from_states(base_states, ft_states)

    visualize.plot_cka_matrix(cka_mat, save_path=str(out_dir / "cka_matrix.png"))
    visualize.plot_cka_diagonal(cka_mat, save_path=str(out_dir / "cka_diagonal.png"))
    print(f"  Saved cka_matrix.png and cka_diagonal.png")

    print(f"\nAll figures saved to {out_dir}/")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke-test the CLI imports (no GPU needed)**

```bash
python -c "from analysis.run_analysis import main; print('imports OK')"
```

Expected: `imports OK`

- [ ] **Step 3: Commit**

```bash
git add analysis/run_analysis.py
git commit -m "feat(analysis): add run_analysis CLI entry point"
```

---

### Task 6: Colab notebook

The notebook trains the model then immediately runs all analyses. Designed to run top-to-bottom on a Colab T4 instance.

**Files:**
- Create: `analysis/interpretability_colab.ipynb`

- [ ] **Step 1: Create the notebook**

Create `analysis/interpretability_colab.ipynb` with the following cells (use `nbformat` or create manually):

**Cell 1 — Install deps:**
```python
# @title Install dependencies
!pip install -q peft>=0.6.0 accelerate>=0.24.0 transformers>=4.35.0 seaborn
```

**Cell 2 — Clone / mount repo:**
```python
# @title Mount Drive and set project root
from google.colab import drive
drive.mount('/content/drive')

import os, sys
PROJECT_ROOT = "/content/drive/MyDrive/ChatPhael"  # adjust if needed
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)
print("Working directory:", os.getcwd())
```

**Cell 3 — Train (skip if already trained):**
```python
# @title Train LoRA model (skip if adapter already exists)
from pathlib import Path
ADAPTER_PATH = "friend_quotes_model_qwen/lora_adapter"

if not Path(ADAPTER_PATH).exists():
    from model_training import train
    train("quotes.txt", "friend_quotes_model_qwen", num_epochs=5)
else:
    print(f"Adapter already exists at {ADAPTER_PATH}, skipping training.")
```

**Cell 4 — LoRA delta norms:**
```python
# @title LoRA delta norms
import matplotlib.pyplot as plt
from analysis.lora_delta import load_and_extract
from analysis import visualize

norms = load_and_extract(ADAPTER_PATH)
fig = visualize.plot_adapter_norms(norms)
plt.show()
```

**Cell 5 — Load both models:**
```python
# @title Load base and fine-tuned models
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

base_tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID, torch_dtype=torch.float16, device_map=DEVICE, trust_remote_code=True
)
base_model.eval()

ft_tok = AutoTokenizer.from_pretrained(ADAPTER_PATH, trust_remote_code=True)
_base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID, torch_dtype=torch.float16, device_map=DEVICE, trust_remote_code=True
)
ft_model = PeftModel.from_pretrained(_base, ADAPTER_PATH)
ft_model.eval()

print("Models loaded.")
```

**Cell 6 — Logit lens comparison:**
```python
# @title Logit lens: base vs fine-tuned
import matplotlib.pyplot as plt
from analysis.logit_lens import LogitLensAnalyzer

with open("quotes.txt") as f:
    quotes = [l.strip() for l in f if l.strip()]

TEST_QUOTE = quotes[0]
print(f"Probing: '{TEST_QUOTE}'")

base_lens = LogitLensAnalyzer(base_model, base_tok).run(TEST_QUOTE)
ft_lens   = LogitLensAnalyzer(ft_model, ft_tok).run(TEST_QUOTE)

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
plt.sca(axes[0])
visualize.plot_logit_lens(base_lens, base_tok, title="Base Model")
plt.sca(axes[1])
visualize.plot_logit_lens(ft_lens, ft_tok, title="Fine-tuned Model")
plt.tight_layout()
plt.show()
```

**Cell 7 — CKA analysis:**
```python
# @title CKA: base vs fine-tuned representations
import random, numpy as np, matplotlib.pyplot as plt
from analysis.logit_lens import collect_hidden_states
from analysis.cka import compute_layer_cka_matrix_from_states

random.seed(42)
probe_quotes = random.sample(quotes, min(30, len(quotes)))

print("Collecting base model hidden states...")
base_states = collect_hidden_states(base_model, base_tok, probe_quotes)
print("Collecting fine-tuned model hidden states...")
ft_states   = collect_hidden_states(ft_model, ft_tok, probe_quotes)

print("Computing CKA matrix...")
cka_mat = compute_layer_cka_matrix_from_states(base_states, ft_states)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
plt.sca(axes[0])
visualize.plot_cka_matrix(cka_mat)
plt.sca(axes[1])
visualize.plot_cka_diagonal(cka_mat)
plt.tight_layout()
plt.show()

print("\nPer-layer CKA diagonal:")
for i, v in enumerate(np.diag(cka_mat)):
    print(f"  Layer {i:2d}: {v:.4f}")
```

- [ ] **Step 2: Verify notebook structure is valid JSON**

```bash
python -c "import json; json.load(open('analysis/interpretability_colab.ipynb')); print('valid JSON')"
```

Expected: `valid JSON`

- [ ] **Step 3: Commit**

```bash
git add analysis/interpretability_colab.ipynb
git commit -m "feat(analysis): add Colab notebook for end-to-end train + interpretability"
```

---

### Task 7: Wire up `collect_hidden_states` for Qwen model structure

The Qwen2.5 model nests layers at `model.model.layers` (not `model.layers`). The hook infrastructure assumes `model.layers`. Fix the integration and add a smoke test.

**Files:**
- Modify: `analysis/logit_lens.py` — accept an optional `layers_attr` parameter
- Modify: `analysis/run_analysis.py` — pass `layers_attr="model.layers"` for Qwen

- [ ] **Step 1: Update `collect_hidden_states` and `LogitLensAnalyzer` in `analysis/logit_lens.py`**

Replace the `collect_hidden_states` signature and body, and the `LogitLensAnalyzer.__init__`, with versions that accept `layers_attr`:

```python
import numpy as np
import torch
from typing import Any
import functools
import operator


def _get_layers(model: Any, layers_attr: str):
    """Resolve a dot-separated attribute path, e.g. 'model.layers'."""
    return functools.reduce(operator.getattribute, layers_attr.split("."), model)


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
                input_ids = enc["input_ids"].to(model.device)
                model(input_ids)
    finally:
        for h in hooks:
            h.remove()

    return {idx: np.concatenate(arrs, axis=0) for idx, arrs in buckets.items()}


class LogitLensAnalyzer:
    def __init__(self, model: Any, tokenizer: Any, layers_attr: str = "model.layers"):
        self.model = model
        self.tokenizer = tokenizer
        self.layers_attr = layers_attr

    def run(self, text: str) -> dict:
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
                self.model(input_ids)
        finally:
            for h in hooks:
                h.remove()

        norm, lm_head = _get_norm_and_head(self.model)

        results: dict = {"input_ids": input_ids[0].cpu().tolist()}
        for layer_idx, hs in hidden_states.items():
            logits = lm_head(norm(hs))
            preds = logits.argmax(dim=-1)[0].cpu().tolist()
            results[layer_idx] = preds

        return results
```

- [ ] **Step 2: Update test for toy model (uses `layers_attr="layers"`)**

In `tests/analysis/test_logit_lens.py`, update both `collect_hidden_states` and `LogitLensAnalyzer` calls to pass `layers_attr="layers"`:

```python
def test_collect_hidden_states_returns_one_entry_per_layer():
    model, tok = _make_model_tokenizer()
    states = collect_hidden_states(model, tok, ["hello"], layers_attr="layers")
    assert set(states.keys()) == {0, 1, 2}


def test_collect_hidden_states_shape():
    model, tok = _make_model_tokenizer()
    states = collect_hidden_states(model, tok, ["hi"], layers_attr="layers")
    for layer_idx, arr in states.items():
        assert arr.ndim == 2
        assert arr.shape[1] == 16


def test_logit_lens_returns_predictions_per_layer():
    model, tok = _make_model_tokenizer()
    analyzer = LogitLensAnalyzer(model, tok, layers_attr="layers")
    result = analyzer.run("hello")
    assert "input_ids" in result
    for key in [0, 1, 2]:
        assert key in result
        assert len(result[key]) == len(result["input_ids"])
```

- [ ] **Step 3: Run full test suite**

```bash
python -m pytest tests/analysis/ -v
```

Expected: all tests pass

- [ ] **Step 4: Commit**

```bash
git add analysis/logit_lens.py tests/analysis/test_logit_lens.py
git commit -m "fix(analysis): support nested layer paths (Qwen model.layers vs toy layers)"
```

---

## Self-Review

**Spec coverage:**
- LoRA: `lora_delta.py` + Task 3 + Task 7 ✓
- Logit Lens: `logit_lens.py` + Tasks 2, 4, 7 ✓
- CKA: `cka.py` + Tasks 1, 5 ✓
- Base vs fine-tuned comparison: `run_analysis.py` + Colab notebook ✓
- Visual output: `visualize.py` + Task 4 ✓
- Colab-runnable: Task 6 ✓

**Placeholder scan:** No TBDs, TODOs, or vague steps found.

**Type consistency:**
- `collect_hidden_states` → `dict[int, np.ndarray]` — used consistently in `cka.py` `compute_layer_cka_matrix_from_states` ✓
- `LogitLensAnalyzer.run()` → `dict` with int keys + `"input_ids"` — consumed by `visualize.plot_logit_lens` ✓
- `load_and_extract` → `dict[int, dict[str, float]]` — consumed by `visualize.plot_adapter_norms` ✓
