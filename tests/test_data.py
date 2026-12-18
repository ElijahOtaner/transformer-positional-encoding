import itertools
import torch
import pytest
from src.data import sample_batch, training_batch, curriculum_dmax, VAL0, FILL0, QRY


def _check(x, y, p, n, d, T):
    B = x.shape[0]
    rows = torch.arange(B)
    body = x[:, : T - 2]
    is_key = body < VAL0
    is_val = (body >= VAL0) & (body < FILL0)
    assert (x[:, T - 2] == QRY).all()
    assert (x[:, T - 1] == x[rows, p]).all()                     # k* copies the target key
    assert (p == T - 1 - d).all()
    assert (is_key.sum(1) == n).all() and (is_val.sum(1) == n).all()
    # every key is immediately followed by a value, so pairs cannot overlap or split
    assert (is_key[:, :-1] == is_val[:, 1:]).all()
    assert not is_key[:, -1].any() and not is_val[:, 0].any()
    # keys distinct within each sequence
    for b in range(B):
        kk = body[b][is_key[b]]
        assert kk.unique().numel() == kk.numel()
    # label = value right after the first (only) occurrence of k* in the body
    first = (body == x[:, T - 1:T]).float().argmax(1)
    assert (first == p).all()
    assert (x[rows, first + 1] == y).all()
    assert ((y >= VAL0) & (y < FILL0)).all()


@pytest.mark.parametrize("T,dlist", [(256, [3, 8, 128, 224, 255]), (512, [3, 256, 480, 511])])
def test_batch_invariants(T, dlist):
    g = torch.Generator().manual_seed(0)
    for dval in dlist:
        B = 400
        n = 2 ** torch.randint(1, 6, (B,), generator=g)
        d = torch.full((B,), dval)
        x, y, p = sample_batch(n, d, T, g)
        _check(x, y, p, n, d, T)


def test_mixed_n_and_d_in_one_batch():
    g = torch.Generator().manual_seed(3)
    B = 600
    n = 2 ** torch.randint(1, 6, (B,), generator=g)
    d = torch.randint(3, 256, (B,), generator=g)
    x, y, p = sample_batch(n, d, 256, g)
    _check(x, y, p, n, d, 256)


def test_exact_uniformity_small_case():
    """T=12, n=3, d=6: target at cells 5,6; the other 2 pairs must be uniform over
    all valid non-overlapping placements. Enumerate them and compare frequencies."""
    T, d, n = 12, 6, 3
    p = T - 1 - d
    body_last = T - 3
    valid = []
    for s1, s2 in itertools.combinations(range(0, body_last), 2):
        if s2 < s1 + 2:
            continue
        cells = {s1, s1 + 1, s2, s2 + 1}
        if cells & {p, p + 1}:
            continue
        if s2 + 1 > body_last:
            continue
        valid.append((s1, s2))
    assert len(valid) == 11

    g = torch.Generator().manual_seed(1)
    B = 110_000
    x, _, pp = sample_batch(torch.full((B,), n), torch.full((B,), d), T, g)
    is_key = x[:, : T - 2] < VAL0
    is_key[:, p] = False
    idx = is_key.nonzero()[:, 1].reshape(B, 2)
    code = idx[:, 0] * 100 + idx[:, 1]
    vals, counts = code.unique(return_counts=True)
    got = {(int(v) // 100, int(v) % 100): int(c) for v, c in zip(vals, counts)}
    assert set(got) == set(valid)                                # no illegal placement, none missing
    expected = B / len(valid)
    sigma = (expected * (1 - 1 / len(valid))) ** 0.5
    for pl in valid:
        assert abs(got[pl] - expected) < 5 * sigma, (pl, got[pl], expected)


def test_no_hot_spots_away_from_target():
    g = torch.Generator().manual_seed(2)
    B = 20_000
    n, d = torch.full((B,), 4), torch.full((B,), 100)
    x, _, p = sample_batch(n, d, 256, g)
    p0 = int(p[0])
    is_key = x[:, : 254] < VAL0
    is_key[:, p0] = False
    freq = is_key.float().mean(0)
    left = freq[: p0 - 1]                                        # left of the target
    assert left.std() / left.mean() < 0.08


def test_same_seed_same_batch():
    outs = []
    for _ in range(2):
        g = torch.Generator().manual_seed(7)
        outs.append(training_batch(100, 1000, 32, g))
    for a, b in zip(*outs):
        assert torch.equal(a, b)


def test_training_batch_curriculum_and_n():
    S, B = 20_000, 4096
    g = torch.Generator().manual_seed(5)
    for step, dmax in [(0, 16), (3000, 72), (6000, 128), (15_000, 128)]:
        x, y, p = training_batch(step, S, B, g)
        d = 255 - p
        assert d.min() >= 3 and d.max() <= dmax
        if step >= 6000:
            assert d.max() > 120                                  # whole range is used
        n = (x[:, :254] < VAL0).sum(1)
        assert set(n.unique().tolist()) <= {2, 4, 8, 16, 32}
        assert len(set(n.unique().tolist())) == 5


# ---- exploratory fixed-d_max option (default must leave the preregistered curriculum untouched)

def test_default_curriculum_is_unchanged():
    S = 30_000
    # linear ramp 16 -> 128 over the first 30% of steps, then constant
    assert [curriculum_dmax(s, S) for s in (0, 4500, 9000, 15_000, 29_999)] == [16, 72, 128, 128, 128]
    for s in (0, 3000, 9000):
        assert curriculum_dmax(s, S, 128, None) == curriculum_dmax(s, S)
    a = training_batch(3000, S, 64, torch.Generator().manual_seed(1))
    b = training_batch(3000, S, 64, torch.Generator().manual_seed(1), dmax_fixed=None)
    for u, v in zip(a, b):
        assert torch.equal(u, v)


def test_dmax_fixed_ignores_the_step_and_limits_distance():
    S, B = 30_000, 4096
    assert curriculum_dmax(0, S, 128, 32) == curriculum_dmax(25_000, S, 128, 32) == 32
    outs = []
    for step in (0, 25_000):
        g = torch.Generator().manual_seed(9)
        outs.append(training_batch(step, S, B, g, dmax_fixed=32))
    for u, v in zip(*outs):
        assert torch.equal(u, v)                                  # step has no effect
    d = 255 - outs[0][2]
    assert d.min() == 3 and d.max() == 32                         # whole range 3..32 used, nothing beyond


def test_dmax_fixed_too_small_is_rejected():
    with pytest.raises(AssertionError):
        curriculum_dmax(0, 1000, 128, 2)


# ---- exploratory n_max option (default must leave the preregistered n-mix untouched)

def test_n_max_default_and_32_are_the_preregistered_mix():
    S = 30_000
    a = training_batch(3000, S, 256, torch.Generator().manual_seed(4))
    b = training_batch(3000, S, 256, torch.Generator().manual_seed(4), n_max=None)
    c = training_batch(3000, S, 256, torch.Generator().manual_seed(4), n_max=32)
    for u, v, w in zip(a, b, c):
        assert torch.equal(u, v) and torch.equal(u, w)


@pytest.mark.parametrize("n_max,expected", [(2, {2}), (4, {2, 4}), (8, {2, 4, 8}), (16, {2, 4, 8, 16})])
def test_n_max_restricts_the_pair_counts(n_max, expected):
    g = torch.Generator().manual_seed(11)
    x, _, _ = training_batch(9000, 30_000, 2048, g, n_max=n_max)
    n = (x[:, :254] < VAL0).sum(1)                                # keys in the body = n
    assert set(n.unique().tolist()) == expected                   # every allowed n appears, nothing else


@pytest.mark.parametrize("bad", [1, 3, 6, 64])
def test_n_max_invalid_is_rejected(bad):
    with pytest.raises(AssertionError):
        training_batch(0, 1000, 4, torch.Generator().manual_seed(0), n_max=bad)
