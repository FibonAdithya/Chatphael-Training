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
    states = collect_hidden_states(model, tok, ["hello"], layers_attr="layers")
    assert set(states.keys()) == {0, 1, 2}


def test_collect_hidden_states_shape():
    model, tok = _make_model_tokenizer()
    states = collect_hidden_states(model, tok, ["hi"], layers_attr="layers")
    for layer_idx, arr in states.items():
        assert arr.ndim == 2  # [n_tokens, hidden_dim]
        assert arr.shape[1] == 16


def test_logit_lens_returns_predictions_per_layer():
    model, tok = _make_model_tokenizer()
    analyzer = LogitLensAnalyzer(model, tok, layers_attr="layers")
    result = analyzer.run("hello")
    assert "input_ids" in result
    for key in [0, 1, 2]:
        assert key in result
        assert len(result[key]) == len(result["input_ids"])
