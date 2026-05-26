import numpy as np


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Linear CKA between representation matrices X and Y.
    X, Y: [n_samples, d] — rows are samples, columns are features.
    Returns scalar in [0, 1].

    Invariant to orthogonal transforms and isotropic scaling.
    """
    # Input validation
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("X and Y must be 2-D arrays")
    if X.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must have the same number of rows (samples)")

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
    base_states: dict[int, np.ndarray],
    ft_states: dict[int, np.ndarray],
) -> np.ndarray:
    """
    Compute CKA between all (base_layer_i, ft_layer_j) pairs.

    base_states, ft_states: {layer_idx: np.ndarray [n_tokens, hidden_dim]}
    Returns: np.ndarray [n_layers, n_layers], entry [i,j] = CKA(base[i], ft[j])
    """
    base_keys = sorted(base_states.keys())
    ft_keys = sorted(ft_states.keys())
    n_layers_base = len(base_keys)
    n_layers_ft = len(ft_keys)
    matrix = np.zeros((n_layers_base, n_layers_ft))
    for i, base_idx in enumerate(base_keys):
        for j, ft_idx in enumerate(ft_keys):
            matrix[i, j] = linear_cka(base_states[base_idx], ft_states[ft_idx])
    return matrix
