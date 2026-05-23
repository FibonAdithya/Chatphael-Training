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
