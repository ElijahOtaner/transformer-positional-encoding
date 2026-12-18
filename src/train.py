"""Train one (mechanism, seed) run.

    python3 -m src.train --mechanism rope --seed 0 [--steps 20000 --lr 0.001 --out DIR]

Defaults come from configs/default.yaml; command-line flags override them.
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # must be set before torch is imported

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from src.data import training_batch, curriculum_dmax
from src.eval import accuracy_at, TEST_SEED, VAL_SEED
from src.model import TinyLM, count_params, MECHANISMS, EXPLORATORY_MECHANISMS, PERM_SEED_OFFSET

VAL_D = (8, 16, 32, 64, 128)     # validation distances (n = 8). 8/16/32 are the failure-rule cells
FAIL_D = (8, 16, 32)


def lr_at(step, lr, warmup):
    """Linear warmup from lr/warmup to lr over `warmup` steps, then constant."""
    return lr * min(1.0, (step + 1) / warmup)


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def run(cfg):
    if cfg["lr"] is None:
        raise ValueError("lr is not set: take it from the shared lr pilot (--lr or configs/default.yaml)")
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    device = pick_device(cfg["device"])
    S, B, T = cfg["steps"], cfg["batch"], cfg["T"]
    torch.manual_seed(cfg["seed"])                       # initialization
    perm_kw = {"perm_seed": PERM_SEED_OFFSET + cfg["seed"]} if cfg["mechanism"] == "alibi_b1_perm2" else {}   # EXPLORATORY v3
    model = TinyLM(cfg["mechanism"], n_layers=cfg.get("n_layers") or 2, **perm_kw).to(device)   # EXPLORATORY --n_layers, default 2
    if perm_kw:
        (out / "perm.json").write_text(json.dumps({"perm_seed": perm_kw["perm_seed"], "perm": model.perm.tolist()}))
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.999),
                            weight_decay=cfg["wd"])
    g = torch.Generator().manual_seed(cfg["seed"])       # data stream (same for every mechanism)

    # EXPLORATORY --resume (default off): continue from out/state.pt, saved at every log row
    start, elapsed = 0, 0.0
    state_path = out / "state.pt"
    resuming = bool(cfg.get("resume")) and state_path.exists()
    if resuming:
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        g.set_state(st["gen"])
        torch.set_rng_state(st["torch_rng"])
        start, elapsed = st["step"], st["elapsed"]
        with open(out / "resumes.txt", "a") as rf:
            rf.write(f"resumed at step {start} on {device}\n")

    val_d = tuple(d for d in VAL_D if d <= T - 1)        # EXPLORATORY --T < 256 drops distances that do not fit
    fields = ["step", "lr", "dmax", "loss", "sec_per_step", "data_checksum"] + [f"A{d}" for d in val_d]
    run_loss = torch.zeros((), device=device)
    chk, n_since = 0, 0
    t0 = t_last = time.perf_counter()
    with open(out / "log.csv", "a" if resuming else "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not resuming:
            w.writeheader()
        for step in range(start, S):
            x, y, _ = training_batch(step, S, B, g, T, cfg["d_train"],
                                     cfg.get("dmax_fixed"), cfg.get("n_max"), cfg.get("ramp_steps"))
            chk += int(x.sum())
            x, y = x.to(device), y.to(device)
            cur_lr = lr_at(step, cfg["lr"], cfg["warmup"])
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            model.train()
            loss = F.cross_entropy(model(x)[:, -1], y)   # loss at the last position only
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
            run_loss += loss.detach()
            n_since += 1

            if (step + 1) % cfg["log_every"] == 0 or step + 1 == S:
                avg = run_loss.item() / n_since            # .item() syncs the device
                if not math.isfinite(avg):
                    raise FloatingPointError(f"non-finite loss at step {step + 1}")
                spp = (time.perf_counter() - t_last) / n_since
                accs = {f"A{d}": accuracy_at(model, d, 8, T, cfg["val_n"], VAL_SEED, device)
                        for d in val_d}
                row = {"step": step + 1, "lr": cur_lr, "dmax": curriculum_dmax(step, S, cfg["d_train"], cfg.get("dmax_fixed"), cfg.get("ramp_steps")),
                       "loss": avg, "sec_per_step": spp, "data_checksum": chk, **accs}
                w.writerow(row)
                f.flush()
                print(f"step {step + 1:>6} loss {avg:.4f} dmax {row['dmax']:>3} "
                      f"A8 {accs['A8']:.2f} A32 {accs['A32']:.2f} A128 {accs.get('A128', float('nan')):.2f} "
                      f"{spp:.3f}s/step", flush=True)
                if cfg.get("ckpt_every") and (step + 1) % cfg["ckpt_every"] == 0:   # EXPLORATORY, default off
                    (out / "ckpt").mkdir(exist_ok=True)
                    torch.save(model.state_dict(), out / "ckpt" / f"step{step + 1}.pt")
                if cfg.get("resume"):                                                # EXPLORATORY, default off
                    tmp = out / "state.pt.tmp"
                    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": g.get_state(),
                                "torch_rng": torch.get_rng_state(), "step": step + 1,
                                "elapsed": elapsed + time.perf_counter() - t0}, tmp)
                    os.replace(tmp, state_path)                                      # atomic: never a half-written state
                run_loss.zero_()
                chk, n_since = 0, 0
                t_last = time.perf_counter()

    final = {d: accuracy_at(model, d, 8, T, cfg["final_n"], TEST_SEED, device) for d in FAIL_D}
    result = {
        "mechanism": cfg["mechanism"], "seed": cfg["seed"], "steps": S, "lr": cfg["lr"],
        "params": n_params, "device": str(device), "torch": torch.__version__,
        "train_seconds": elapsed + time.perf_counter() - t0,
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "final_A": {str(d): a for d, a in final.items()},
        "min_short_A": min(final.values()),               # the lr-pilot metric
        "passed_failure_rule": all(a >= 0.90 for a in final.values()),
    }
    (out / "final.json").write_text(json.dumps(result, indent=2))
    torch.save(model.state_dict(), out / "final.pt")
    return result


def load_cfg(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--mechanism", required=True, choices=MECHANISMS + EXPLORATORY_MECHANISMS)
    p.add_argument("--seed", type=int, required=True)
    for k in ("steps", "batch", "warmup", "log_every", "val_n", "final_n", "dmax_fixed", "n_max", "T", "n_layers", "ramp_steps", "ckpt_every"):
        p.add_argument(f"--{k}", type=int)
    for k in ("lr", "wd", "clip"):
        p.add_argument(f"--{k}", type=float)
    p.add_argument("--device")
    p.add_argument("--resume", action="store_true", default=None, help="EXPLORATORY: save state and continue an interrupted run")
    p.add_argument("--out")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    for k, v in vars(a).items():
        if k != "config" and v is not None:
            cfg[k] = v
    if cfg.get("out") is None:
        cfg["out"] = f"results/runs/{cfg['mechanism']}_seed{cfg['seed']}"
    return cfg


if __name__ == "__main__":
    print(json.dumps(run(load_cfg()), indent=2))
