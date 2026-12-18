import torch

from scripts.tag_ablation import (tag_basis, random_basis, projector, other_pairs, swap_keys,
                                  patched_logits, rates, ablation_data, fit_probe)
from scripts.tag_probe import block1_features
from src.data import sample_batch, N_KEY
from src.model import TinyLM


def _batch(B=6, T=64, n=4, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x, y, p = sample_batch(torch.full((B,), n), torch.full((B,), d), T, g)
    return x, y, p, other_pairs(x, p, y, g)


def _model(mech="alibi"):
    torch.manual_seed(0)
    return TinyLM(mech, n_layers=2, max_len=64)


def test_projectors_are_orthogonal_and_have_the_right_rank():
    g = torch.Generator().manual_seed(1)
    W, sd = torch.randn(128, 64, generator=g), torch.rand(128, generator=g) + 0.5
    Q = tag_basis(W, sd)
    assert torch.allclose(Q.T @ Q, torch.eye(128), atol=1e-4)
    for Qr in (Q, random_basis(128, 16, g)):
        P = projector(Qr, 16)
        assert torch.allclose(P @ P, P, atol=1e-4) and round(torch.trace(P).item()) == 16


def test_tag_basis_spans_the_probe_readout():
    """Projecting the probe's raw-space read-out onto the top-63 tag directions loses nothing."""
    g = torch.Generator().manual_seed(2)
    W, sd = torch.randn(128, 64, generator=g), torch.rand(128, generator=g) + 0.5
    U = W / sd[:, None]
    U = U - U.mean(1, keepdim=True)
    assert torch.allclose(projector(tag_basis(W, sd), 63) @ U, U, atol=1e-4)


def test_other_pair_is_a_different_key_with_a_different_value():
    x, y, p, q = _batch()
    assert (q >= 0).all()
    rows = torch.arange(len(x))
    assert (q != p).all() and (x[rows, q] < N_KEY).all() and (x[rows, q + 1] != y).all()


def test_swap_exchanges_exactly_the_two_keys():
    x, y, p, q = _batch()
    xs = swap_keys(x, p, q)
    rows = torch.arange(len(x))
    assert (xs[rows, p] == x[rows, q]).all() and (xs[rows, q] == x[rows, p]).all()
    changed = (xs != x).sum(1)
    assert (changed == 2).all()


def test_zero_projector_reproduces_the_model():
    for mech in ("alibi", "alibi_b1", "nope"):
        m = _model(mech)
        x, y, p, q = _batch()
        out = patched_logits(m, x, swap_keys(x, p, q), p, q, torch.zeros(128, 128))
        with torch.no_grad():
            assert torch.allclose(out, m(x)[:, -1], atol=1e-5)


def test_full_projector_replaces_the_value_positions_completely():
    m = _model()
    x, y, p, q = _batch()
    xs = swap_keys(x, p, q)
    out = patched_logits(m, x, xs, p, q, torch.eye(128))
    with torch.no_grad():
        _, h1 = block1_features(m, x)
        _, h1s = block1_features(m, xs)
        rows = torch.arange(len(x))
        for pos in (p + 1, q + 1):
            h1[rows, pos] = h1s[rows, pos]
        rope, biases = m.position_terms(x.shape[1], x.device)
        ref = m.head(m.ln_f(m.blocks[1](h1, rope, biases[1])))[:, -1]
    assert torch.allclose(out, ref, atol=1e-5)


def test_patch_touches_only_the_two_value_positions():
    """Patching must not change block-1 outputs at any other position: check via a projector that
    would change everything if it were applied everywhere."""
    m = _model()
    x, y, p, q = _batch(B=1)
    xs = swap_keys(x, p, q)
    seen = {}
    hook = m.blocks[1].register_forward_pre_hook(lambda mod, args: seen.setdefault("h", args[0].clone()))
    patched_logits(m, x, xs, p, q, torch.eye(128))
    hook.remove()
    with torch.no_grad():
        _, h1 = block1_features(m, x)
    diff = (seen["h"] - h1).abs().sum(-1)[0]
    assert set(diff.nonzero().flatten().tolist()) <= {p.item() + 1, q.item() + 1}


def test_rates():
    logits = torch.tensor([[0., 5, 0], [5., 0, 0], [0., 0, 5], [0., 5, 0]])
    y, y2 = torch.tensor([1, 1, 2, 0]), torch.tensor([0, 0, 1, 1])
    assert rates(logits, y, y2) == (0.5, 0.5)


def test_ablation_data_is_fixed_and_keeps_only_usable_rows():
    a, b = ablation_data(N=50, T=64, d=16, n=4), ablation_data(N=50, T=64, d=16, n=4)
    assert all(torch.equal(u, v) for u, v in zip(a, b))
    x, y, p, q, y2 = a
    assert (y2 != y).all() and len(x) <= 50


def test_fit_probe_learns_a_separable_problem():
    g = torch.Generator().manual_seed(3)
    y = torch.randint(0, 8, (400,), generator=g)
    X = torch.randn(400, 16, generator=g) * 0.1
    X[torch.arange(400), y] += 3.0
    W, b, mu, sd = fit_probe(X, y, n_classes=8)
    assert ((((X - mu) / sd) @ W + b).argmax(-1) == y).float().mean() > 0.95
