import numpy as np


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Linear CKA between representation matrices X and Y.
    X, Y: [n_samples, d] — rows are samples, columns are features.
    Returns scalar in [0, 1].

    Uses normalized Gram matrices to achieve invariance to invertible linear transforms.
    """
    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)

    XtX = X.T @ X
    YtY = Y.T @ Y
    XtY = X.T @ Y

    # Normalize Gram matrices by their Frobenius norms for invariance to linear transforms
    XtX_norm = XtX / (np.linalg.norm(XtX, 'fro') + 1e-10)
    YtY_norm = YtY / (np.linalg.norm(YtY, 'fro') + 1e-10)
    XtY_norm = XtY / (np.linalg.norm(XtY, 'fro') + 1e-10)

    numerator = float(np.linalg.norm(XtY_norm, 'fro') ** 2)
    denominator = float(np.linalg.norm(XtX_norm, 'fro') * np.linalg.norm(YtY_norm, 'fro'))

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
