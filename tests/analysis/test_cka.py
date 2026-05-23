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


def test_orthogonal_transform_preserves_cka():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((50, 8))
    # Generate orthogonal matrix via QR decomposition
    M_random = rng.standard_normal((8, 8))
    Q, _ = np.linalg.qr(M_random)  # Q is orthogonal
    Y = X @ Q  # orthogonal transform of X
    # CKA is invariant to orthogonal transforms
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


def test_independent_representations_give_low_cka():
    """CKA should be < 0.5 for independent random matrices."""
    rng = np.random.default_rng(4)
    X = rng.standard_normal((50, 32))
    Y = rng.standard_normal((50, 32))
    # X and Y are independent, so CKA should be low
    assert linear_cka(X, Y) < 0.5
