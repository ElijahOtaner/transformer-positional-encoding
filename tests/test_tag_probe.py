import torch

from scripts.tag_probe import block1_features, value_examples, probe_accuracy, tag_probe
from src.data import FILL0, VAL0, sample_batch
from src.model import TinyLM, MECHANISMS
from tests.test_attention_probe import _peaky_model


def test_block1_features_match_the_real_forward_pass():
    """h1 fed through the rest of the model must reproduce the model's logits."""
    for mech in MECHANISMS + ("alibi_b1", "alibi_b2"):
        m = _peaky_model(mech)
        x = torch.randint(0, 161, (2, 40))
        _, h1 = block1_features(m, x)
        rope, biases = m.position_terms(40, "cpu")
        with torch.no_grad():
            h = h1
            for blk, bias in zip(m.blocks[1:], biases[1:]):
                h = blk(h, rope, bias)
            assert torch.allclose(m.head(m.ln_f(h)), m(x), atol=1e-5), mech


def test_value_examples_pick_value_positions_and_their_keys():
    x = torch.full((1, 12), FILL0)
    x[0, 2], x[0, 3] = 10, VAL0 + 5           # key 10 -> value at 3
    x[0, 6], x[0, 7] = 20, VAL0 + 9           # key 20 -> value at 7
    feats = torch.arange(12).float()[None, :, None]   # feature = position
    X, y = value_examples(x, feats)
    assert X.squeeze(-1).tolist() == [3.0, 7.0]
    assert y.tolist() == [10, 20]


def test_value_examples_on_generated_data_label_every_pair():
    g = torch.Generator().manual_seed(0)
    x, _, _ = sample_batch(torch.full((4,), 8), torch.full((4,), 32), 256, g)
    _, y = value_examples(x, torch.zeros(4, 256, 1))
    assert len(y) == 4 * 8 and bool((y < 64).all())    # 8 values per sequence, every label is a key


def test_probe_accuracy_separates_decodable_from_random_labels():
    torch.manual_seed(0)
    y = torch.randint(0, 64, (4000,))
    X_good = torch.nn.functional.one_hot(y, 64).float() + 0.1 * torch.randn(4000, 64)
    assert probe_accuracy(X_good[:3000], y[:3000], X_good[3000:], y[3000:]) > 0.95
    X_bad = torch.randn(4000, 64)
    assert probe_accuracy(X_bad[:3000], y[:3000], X_bad[3000:], y[3000:]) < 0.06


def test_input_probe_is_at_chance_on_an_untrained_model():
    """The block-1 input at a value position is the value's embedding, independent of the key."""
    r = tag_probe(TinyLM("nope"), n_train=300, n_test=200)
    assert r["input"] < 0.06
