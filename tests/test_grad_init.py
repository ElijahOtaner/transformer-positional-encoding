"""EXPLORATORY gradient-at-init analysis (scripts/grad_init.py)."""
import torch

from scripts.grad_init import bias_only_pt, block2_score_grads, T
from scripts.experiment3_init_check import build
from src.data import sample_batch


def test_bias_only_pt():
    assert bias_only_pt(torch.arange(T), 0.0, 37).item() == torch.tensor(1 / T).item()      # no bias -> uniform
    w = torch.exp(-0.25 * torch.arange(T).float())
    assert torch.isclose(bias_only_pt(torch.arange(T), 0.25, 5), w[5] / w.sum())


def _batch(N=6, d=9):
    g = torch.Generator().manual_seed(1)
    return sample_batch(torch.full((N,), 4), torch.full((N,), d), T, g)


def test_grads_match_the_softmax_identity():
    """dL/ds_j = p_j (v_j - vbar) . g for one head: check sum_j dL/ds_j = 0 (softmax shift invariance) and that
    the hand-built forward reproduces the model's own logits."""
    m = build("alibi", 300)
    x, y, _ = _batch()
    G, P, _ = block2_score_grads(m, x, y)
    assert (G.sum(-1).abs() <= 1e-4 * G.abs().sum(-1) + 1e-15).all()
    assert torch.allclose(P.sum(-1), torch.ones_like(P.sum(-1)), atol=1e-5)


def test_hand_forward_matches_model():
    """The re-implemented block 2 must give the same attention as the model's own forward (via its biases)."""
    from scripts.attention_probe import attention_probs
    for arm in ("alibi", "alibi_b1_perm2", "alibi_b1"):
        m = build(arm, 301)
        x, y, _ = _batch()
        _, P, loss = block2_score_grads(m, x, y)
        assert torch.allclose(P, attention_probs(m, x)[1][:, :, -1, :], atol=1e-6), arm
        with torch.no_grad():
            ref = torch.nn.functional.cross_entropy(m(x)[:, -1], y).item()     # the training loss
        assert abs(loss - ref) < 1e-5, arm
