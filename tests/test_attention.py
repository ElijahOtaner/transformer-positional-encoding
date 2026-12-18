import math
import pytest
import torch
import torch.nn.functional as F

from src.attention import alibi_slopes, alibi_bias, rope_cos_sin, apply_rope
from src.model import TinyLM, count_params, MECHANISMS


def test_alibi_slopes_and_bias():
    s = alibi_slopes(4)
    assert torch.allclose(s, torch.tensor([1 / 4, 1 / 16, 1 / 64, 1 / 256]))
    T = 9
    b = alibi_bias(T, s)
    assert b.shape == (4, T, T)
    for h in range(4):
        for i in range(T):
            for j in range(T):
                if j <= i:
                    assert b[h, i, j].item() == pytest.approx(-s[h].item() * (i - j))
                else:
                    assert b[h, i, j] == float("-inf")


def test_rope_relative_position_property():
    torch.manual_seed(0)
    T, dh = 64, 32
    cos, sin = rope_cos_sin(T, dh, "cpu")
    q0, k0 = torch.randn(dh), torch.randn(dh)
    q = q0.expand(1, 1, T, dh).clone()        # same vector at every position
    k = k0.expand(1, 1, T, dh).clone()
    qr, kr = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    for (i, j, s) in [(10, 3, 20), (40, 40, 7), (5, 0, 50)]:
        a = (qr[0, 0, i] * kr[0, 0, j]).sum()
        b = (qr[0, 0, i + s] * kr[0, 0, j + s]).sum()   # both positions shifted by s
        assert torch.allclose(a, b, atol=1e-4)
    # the score really does change when the gap changes
    assert not torch.allclose((qr[0, 0, 10] * kr[0, 0, 3]).sum(), (qr[0, 0, 10] * kr[0, 0, 5]).sum(), atol=1e-4)
    # rotation preserves norms
    assert torch.allclose(qr.norm(dim=-1), q.norm(dim=-1), atol=1e-4)


def test_sdpa_matches_manual_attention_with_alibi():
    """Checks the 1/sqrt(d) scale hits q.k only and the ALiBi bias is added unscaled."""
    torch.manual_seed(1)
    B, H, T, dh = 2, 4, 12, 32
    q, k, v = (torch.randn(B, H, T, dh) for _ in range(3))
    bias = alibi_bias(T, alibi_slopes(H))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[None])
    s = q @ k.transpose(-1, -2) / math.sqrt(dh) + bias[None]
    ref = torch.softmax(s, dim=-1) @ v
    assert torch.allclose(out, ref, atol=1e-5)


@pytest.mark.parametrize("mech", MECHANISMS)
def test_causal_mask(mech):
    """Changing token t must not change outputs at positions < t, and must change position t."""
    torch.manual_seed(2)
    m = TinyLM(mech).eval()
    x = torch.randint(0, 161, (3, 40))
    x2 = x.clone()
    t = 25
    x2[:, t] = (x2[:, t] + 1) % 161
    with torch.no_grad():
        a, b = m(x), m(x2)
    assert torch.allclose(a[:, :t], b[:, :t], atol=1e-6)
    assert not torch.allclose(a[:, t], b[:, t], atol=1e-6)


def test_param_counts():
    for mech in ("rope", "alibi", "nope"):
        assert count_params(TinyLM(mech)) == 438_177
    assert count_params(TinyLM("learned")) == 470_945


@pytest.mark.parametrize("mech", MECHANISMS)
def test_output_shape(mech):
    m = TinyLM(mech).eval()
    assert m(torch.randint(0, 161, (2, 256))).shape == (2, 256, 161)


@pytest.mark.parametrize("mech", ["rope", "alibi", "nope"])
def test_runs_beyond_training_length(mech):
    m = TinyLM(mech).eval()
    with torch.no_grad():
        out = m(torch.randint(0, 161, (1, 512)))
    assert out.shape == (1, 512, 161) and torch.isfinite(out).all()


def test_learned_absolute_undefined_beyond_255():
    m = TinyLM("learned").eval()
    with pytest.raises(ValueError):
        m(torch.randint(0, 161, (1, 257)))


@pytest.mark.parametrize("mech", MECHANISMS)
def test_position_enters_only_where_intended(mech):
    """On a constant sequence every value vector is identical, so attention (whatever its
    weights) returns that same vector at every position. RoPE, ALiBi and NoPE only change
    the attention weights, so their outputs are identical at all positions. Learned absolute
    adds a position vector to the input, so its outputs differ across positions."""
    torch.manual_seed(3)
    m = TinyLM(mech).eval()
    with torch.no_grad():
        out = m(torch.full((1, 8), 7))
    same = torch.allclose(out[0, 1], out[0, 5], atol=1e-5)
    assert same == (mech != "learned")
