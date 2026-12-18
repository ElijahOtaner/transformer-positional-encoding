"""EXPLORATORY hybrids: RoPE in both blocks, ALiBi bias in one block only.
rope_alibi1 -> bias in block 1, rope_alibi2 -> bias in block 2."""
import pytest
import torch

from scripts.attention_probe import attention_probs, block_probs
from src.attention import rope_cos_sin, alibi_bias
from src.model import TinyLM, count_params, MECHANISMS, EXPLORATORY_MECHANISMS
from tests.test_attention_probe import _peaky_model

BIASED = {"rope_alibi1": 0, "rope_alibi2": 1}       # expected 0-based block with the bias


def _pair(mech):
    """A hybrid and a plain RoPE model with identical weights."""
    hyb = _peaky_model(mech)
    rope = TinyLM("rope").eval()
    rope.load_state_dict(hyb.state_dict())
    return hyb, rope


def test_official_mechanisms_untouched():
    assert MECHANISMS == ("learned", "rope", "alibi", "nope")
    assert EXPLORATORY_MECHANISMS == ("rope_alibi1", "rope_alibi2", "alibi_b1", "alibi_b2", "alibi_b1_perm2")


@pytest.mark.parametrize("mech", list(BIASED))
def test_param_count_matches_rope(mech):
    assert count_params(TinyLM(mech)) == count_params(TinyLM("rope")) == 438_177


@pytest.mark.parametrize("mech", list(BIASED))
def test_zero_slopes_reproduce_plain_rope(mech):
    """With every slope 0 the bias is only the causal mask, so the hybrid IS plain RoPE: the single change is the bias."""
    hyb, rope = _pair(mech)
    hyb.slopes.zero_()
    x = torch.randint(0, 161, (3, 40))
    with torch.no_grad():
        assert torch.allclose(hyb(x), rope(x), atol=1e-5)


@pytest.mark.parametrize("mech", list(BIASED))
def test_real_slopes_change_the_output(mech):
    hyb, rope = _pair(mech)
    x = torch.randint(0, 161, (3, 40))
    with torch.no_grad():
        assert not torch.allclose(hyb(x), rope(x), atol=1e-3)


@pytest.mark.parametrize("mech", list(BIASED))
def test_bias_in_one_block_only(mech):
    hyb, _ = _pair(mech)
    T = 30
    rope, biases = hyb.position_terms(T, "cpu")
    assert rope is not None
    for b, bias in enumerate(biases):
        if b == BIASED[mech]:
            assert torch.equal(bias, alibi_bias(T, hyb.slopes))
        else:
            assert bias is None


@pytest.mark.parametrize("mech", list(BIASED))
def test_only_the_biased_block_is_distance_penalized(mech):
    """Given each block's real input h: in the biased block, log p_hybrid - log p_rope = -m_h (i - j) + (row constant);
    in the other block the real probabilities equal plain RoPE attention."""
    hyb, _ = _pair(mech)
    x = torch.randint(0, 161, (2, 30))
    T = x.shape[1]
    cos_sin = rope_cos_sin(T, hyb.dh, "cpu")
    _, biases = hyb.position_terms(T, "cpu")
    i = torch.arange(T)[:, None]
    j = torch.arange(T)[None, :]
    expect = -hyb.slopes[:, None, None] * (i - j).float()               # (H, T, T)
    with torch.no_grad():
        p_real = attention_probs(hyb, x)
        h = hyb.tok(x)
        for b, blk in enumerate(hyb.blocks):
            p_rope = block_probs(blk, h, cos_sin, None)[0]
            if b == BIASED[mech]:
                resid = p_real[b].log() - p_rope.log() - expect[None]
                for r in range(T):                                       # row-constant on the allowed keys
                    row = resid[:, :, r, :r + 1]
                    assert torch.allclose(row, row[..., :1].expand_as(row), atol=1e-3)
            else:
                assert torch.allclose(p_real[b], p_rope, atol=1e-6)
            h = blk(h, cos_sin, biases[b])


@pytest.mark.parametrize("mech", list(BIASED))
def test_causal(mech):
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


# ---- the 2x2 factorial on the NoPE base: bias in block 1 {no, yes} x block 2 {no, yes}
#      nope (neither), alibi_b1 (block 1 only), alibi_b2 (block 2 only), alibi (both)

SINGLE = {"alibi_b1": 0, "alibi_b2": 1}        # 0-based block that keeps the bias
FACTORIAL = ("nope", "alibi_b1", "alibi_b2", "alibi")


@pytest.mark.parametrize("mech", list(SINGLE))
def test_single_block_terms_and_params(mech):
    m = TinyLM(mech)
    rope, biases = m.position_terms(30, "cpu")
    assert rope is None
    k = SINGLE[mech]
    assert torch.equal(biases[k], alibi_bias(30, m.slopes)) and biases[1 - k] is None
    assert count_params(m) == 438_177


@pytest.mark.parametrize("mech", list(SINGLE))
def test_single_block_with_zero_slopes_is_nope(mech):
    m = _peaky_model(mech)
    nope = TinyLM("nope").eval()
    nope.load_state_dict(m.state_dict())
    m.slopes.zero_()
    x = torch.randint(0, 161, (3, 40))
    with torch.no_grad():
        assert torch.allclose(m(x), nope(x), atol=1e-5)


@pytest.mark.parametrize("mech", list(SINGLE))
def test_single_block_matches_alibi_in_its_block_and_nope_in_the_other(mech):
    """Same weights. Given each block's real input, the biased block's attention equals ALiBi's attention
    on that input, and the other block's attention is plain causal (no bias)."""
    m = _peaky_model(mech)
    x = torch.randint(0, 161, (2, 30))
    T = x.shape[1]
    bias = alibi_bias(T, m.slopes)
    k = SINGLE[mech]
    with torch.no_grad():
        p = attention_probs(m, x)
        h = m.tok(x)
        for b, blk in enumerate(m.blocks):
            expect = block_probs(blk, h, None, bias if b == k else None)[0]
            assert torch.allclose(p[b], expect, atol=1e-6), b
            other = block_probs(blk, h, None, None if b == k else bias)[0]
            assert not torch.allclose(p[b], other, atol=1e-3), b          # the two cases really differ
            h = blk(h, None, bias if b == k else None)
        alibi = TinyLM("alibi").eval()
        alibi.load_state_dict(m.state_dict())
        assert not torch.allclose(m(x), alibi(x), atol=1e-3)              # the other block's bias really is gone


@pytest.mark.parametrize("mech", list(SINGLE))
def test_single_block_causal(mech):
    torch.manual_seed(2)
    m = TinyLM(mech).eval()
    x = torch.randint(0, 161, (3, 40))
    x2 = x.clone()
    x2[:, 25] = (x2[:, 25] + 1) % 161
    with torch.no_grad():
        a, b = m(x), m(x2)
    assert torch.allclose(a[:, :25], b[:, :25], atol=1e-6)
    assert not torch.allclose(a[:, 25], b[:, 25], atol=1e-6)


def test_factorial_arms_share_initial_weights_for_a_seed():
    """Paired design: for one seed the four arms start from identical weights, so only the bias differs."""
    states = {}
    for mech in FACTORIAL:
        torch.manual_seed(300)
        states[mech] = TinyLM(mech).state_dict()
    ref = states["nope"]
    for mech in FACTORIAL[1:]:
        assert states[mech].keys() == ref.keys()
        assert all(torch.equal(states[mech][k], ref[k]) for k in ref), mech
