"""Key-value recall data generator.

Sequence layout (length T, positions 0 .. T-1):
    body  : positions 0 .. T-3   (n key-value pairs on a filler background)
    QRY   : position T-2
    k*    : position T-1         (copy of the target pair's key)

The target key sits at p = T - 1 - d, so d is measured from the query key
(position T-1), not from QRY. The label is the target's value token.
Loss is taken at position T-1 only (done in train.py, not here).
"""
import torch

# Token ids (vocabulary size 161)
KEY0, VAL0, FILL0, QRY = 0, 64, 128, 160
N_KEY, N_VAL, N_FILL = 64, 64, 32
VOCAB = 161


def sample_batch(n, d, T, g):
    """Sample one batch.

    n, d : LongTensors of shape (B,), pairs per sequence and target distance.
    T    : sequence length.
    g    : torch.Generator (CPU). All randomness comes from it.

    Returns x (B, T) tokens, y (B,) value token labels, p (B,) target key positions.
    """
    n, d = n.long(), d.long()
    B = n.numel()
    assert (d >= 3).all() and (d <= T - 1).all(), "need 3 <= d <= T-1"
    assert (n >= 1).all() and int(n.max()) <= N_KEY, "need 1 <= n <= 64"

    p = T - 1 - d              # target key position
    m = n - 1                  # number of other pairs
    L = T - 4                  # body cells left after removing the target pair
    M = int(m.max())
    assert 2 * M <= L, "too many pairs for this length"

    # ---- place the m other pairs uniformly among non-overlapping arrangements.
    # Remove cells p, p+1 and glue the left and right segments (L cells in all).
    # Contraction trick: m dominoes in L cells <-> m distinct sorted indices
    # u in {0, ..., L-m-1}, with domino starts s_k = u_k + k. Uniform u gives
    # uniform arrangements. A domino starting at glued cell p-1 would straddle
    # the join, so those rows are rejected and resampled (rejection from a
    # uniform distribution stays uniform on the allowed set).
    k = torch.arange(M)
    cols = torch.arange(L)
    start = torch.zeros(B, M, dtype=torch.long)
    todo = torch.arange(B)
    while todo.numel() > 0:
        mt, pt = m[todo], p[todo]
        sc = torch.rand(todo.numel(), L, generator=g)
        sc[cols[None, :] >= (L - mt)[:, None]] = float("inf")   # only indices < L-m
        u = sc.argsort(1)[:, :M]                                # m smallest scores = random m-subset
        valid = k[None, :] < mt[:, None]
        u = torch.where(valid, u, torch.full_like(u, L)).sort(1).values
        s = u + k[None, :]
        bad = (valid & (s == (pt - 1)[:, None])).any(1)
        start[todo[~bad]] = s[~bad]
        todo = todo[bad]
    pos = torch.where(start < p[:, None], start, start + 2)    # glued -> real coordinates

    # ---- fill tokens
    N = M + 1
    x = FILL0 + torch.randint(0, N_FILL, (B, T), generator=g)
    keys = torch.rand(B, N_KEY, generator=g).argsort(1)[:, :N]  # distinct keys per sequence
    vals = VAL0 + torch.randint(0, N_VAL, (B, N), generator=g)  # values may repeat
    rows = torch.arange(B)
    x[rows, p] = keys[:, 0]
    x[rows, p + 1] = vals[:, 0]
    for j in range(M):
        ok = j < m
        r, q = rows[ok], pos[ok, j]
        x[r, q] = keys[ok, j + 1]
        x[r, q + 1] = vals[ok, j + 1]
    x[:, T - 2] = QRY
    x[:, T - 1] = keys[:, 0]
    return x, vals[:, 0], p


def curriculum_dmax(step, S, d_train=128, dmax_fixed=None, ramp_steps=None):
    """Largest allowed target distance at this step: linear from 16 to d_train
    over the first 30% of the S steps, then constant.

    dmax_fixed (EXPLORATORY, default None = the preregistered curriculum): if set,
    d_max is this constant from step 0 and the ramp is not used.

    ramp_steps (EXPLORATORY, default None = 30% of S): length of the ramp in steps, so a longer
    run can keep the same ramp as a 30,000-step run (9,000)."""
    if dmax_fixed is not None:
        assert 3 <= dmax_fixed, "need dmax_fixed >= 3"
        return int(dmax_fixed)
    ramp = 0.3 * S if ramp_steps is None else ramp_steps
    frac = min(step / ramp, 1.0)
    return round(16 + frac * (d_train - 16))


def training_batch(step, S, B, g, T=256, d_train=128, dmax_fixed=None, n_max=None, ramp_steps=None):
    """One training batch, with the curriculum applied to the distance.

    n_max (EXPLORATORY, default None = the preregistered mix {2, 4, 8, 16, 32}): if set,
    n is drawn uniformly from the powers of two up to n_max, e.g. n_max=8 -> {2, 4, 8}."""
    dmax = curriculum_dmax(step, S, d_train, dmax_fixed, ramp_steps)
    if n_max is None:
        n_max = 32
    assert n_max in (2, 4, 8, 16, 32), "n_max must be one of 2, 4, 8, 16, 32"
    n = 2 ** torch.randint(1, n_max.bit_length(), (B,), generator=g)   # n_max=32 -> {2,...,32}
    d = torch.randint(3, dmax + 1, (B,), generator=g)          # Uniform[3, dmax]
    return sample_batch(n, d, T, g)
