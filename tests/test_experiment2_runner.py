import json

from scripts.experiment2_runner import escaped, batches, stop_now, command, run_dir, ARMS, SEEDS


def _log(path, vals):
    """Write a log.csv whose min(A8, A16, A32) at row i is vals[i] (steps 250, 500, ...)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["step,A8,A16,A32"] + [f"{250 * (i + 1)},1.0,{v},0.99" for i, v in enumerate(vals)]
    path.write_text("\n".join(lines) + "\n")
    return path


def _finish(root, arm, seed, vals):
    _log(run_dir(root, arm, seed) / "log.csv", vals)
    (run_dir(root, arm, seed) / "final.json").write_text(json.dumps({}))


def test_escape_needs_two_consecutive_rows(tmp_path):
    assert escaped(_log(tmp_path / "a.csv", [0.3, 0.95, 0.4, 0.3])) is None        # a single spike is not an escape
    assert escaped(_log(tmp_path / "b.csv", [0.3, 0.92, 0.91, 0.99])) == 500
    assert escaped(_log(tmp_path / "c.csv", [0.3, 0.89, 0.95, 0.97])) == 750       # 0.89 does not count
    assert escaped(_log(tmp_path / "d.csv", [0.3, 0.3, 0.3, 0.93])) == 1000       # the final row alone counts
    assert escaped(_log(tmp_path / "e.csv", [0.3, 0.3])) is None


def test_order_and_batches(tmp_path):
    got = list(batches(tmp_path, 3))
    assert [a for a, _ in got] == ["alibi"] * 3 + ["alibi_b1"] * 3 + ["nope"] * 3 + ["alibi_b2"] * 3
    assert got[0] == ("alibi", [300, 301, 302]) and got[2] == ("alibi", [306, 307])
    assert ARMS[0] == "alibi" and SEEDS == tuple(range(300, 308))


def test_finished_runs_are_skipped(tmp_path):
    for s in (300, 301, 302):
        _finish(tmp_path, "alibi", s, [0.95, 0.95])
    assert next(batches(tmp_path, 3)) == ("alibi", [303, 304, 305])


def test_early_stop_after_four_non_escapes(tmp_path):
    for s in (300, 301, 302):
        _finish(tmp_path, "alibi", s, [0.3, 0.3])
    assert not stop_now(tmp_path)
    _finish(tmp_path, "alibi", 303, [0.95, 0.96])                                 # an escape does not count
    assert not stop_now(tmp_path)
    _finish(tmp_path, "alibi_b1", 300, [0.3, 0.3])                                # other arms do not count
    assert not stop_now(tmp_path)
    _finish(tmp_path, "alibi", 304, [0.3, 0.3])
    assert stop_now(tmp_path)


def test_command_uses_the_preregistered_options(tmp_path):
    c = command(tmp_path, "alibi_b2", 305, "cuda")
    s = " ".join(c[1:])
    assert s == f"-m src.train --mechanism alibi_b2 --seed 305 --ckpt_every 250 --resume --device cuda --out {tmp_path}/alibi_b2_seed305"
