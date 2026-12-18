import json
from src.pilot import pick_lr, main, LRS
from src.model import MECHANISMS


def _table(*rows):
    """One per-mechanism metric list for each lr in LRS, in order."""
    assert len(rows) == len(LRS)
    return {lr: dict(zip(MECHANISMS, v)) for lr, v in zip(LRS, rows)}


def test_max_min_picks_best_worst_case_not_best_average():
    # LRS[0]: great average but one mechanism collapses; LRS[1]: modest but no collapse
    t = _table([0.95, 0.95, 0.95, 0.05], [0.60, 0.55, 0.50, 0.45],
               [0.30, 0.30, 0.30, 0.30], [0.10, 0.10, 0.10, 0.10])
    winner, worst, tied = pick_lr(t)
    assert winner == LRS[1] and worst[LRS[1]] == 0.45


def test_tie_returns_none():
    t = _table([0.5, 0.6, 0.7, 0.8], [0.5, 0.9, 0.9, 0.9],
               [0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1])
    winner, _, tied = pick_lr(t)
    assert winner is None and set(tied) == {LRS[0], LRS[1]}


def test_end_to_end_tiny_pilot_and_resume(tmp_path, capsys):
    s = main(["--steps", "10", "--out-dir", str(tmp_path)])
    n_cells = len(LRS) * len(MECHANISMS)
    assert len(list(tmp_path.glob("*/final.json"))) == n_cells
    assert set(s["worst"]) == {f"{lr:g}" for lr in LRS}
    # every cell used the same seed
    seeds = {json.load(open(f))["seed"] for f in tmp_path.glob("*/final.json")}
    assert seeds == {100}
    capsys.readouterr()
    main(["--steps", "10", "--out-dir", str(tmp_path)])      # second call must skip every cell
    assert capsys.readouterr().out.count("skip") == n_cells