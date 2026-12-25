"""Cross-evaluation for Experiment 1: every final blue vs every final red pool."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

import __main__

from arena.exp1 import ARTIFACTS, HELD_OUT, Blue, Env, evaluate

__main__.Blue = Blue  # arms were pickled from `python -m arena.exp1`
from arena.red import random_spec

ARMS = [("v0", "node"), ("v0", "graph"), ("v1", "node"), ("v1", "graph")]


def main(out: str, n_accounts: int = 3000, seed: int = 7):
    env = Env(n_accounts, seed)
    arms = {f"{r}/{b}": pickle.load(open(ARTIFACTS / f"arm_{r}_{b}.pkl", "rb")) for r, b in ARMS}
    rng = np.random.default_rng(99)
    pools = {}
    for name, a in arms.items():
        pools[name] = [s for p in a["pool"].values() for s in p]
    prng = np.random.default_rng(54321)
    heldout = [random_spec(HELD_OUT, prng) for _ in range(80)]
    table = {}
    for bname, a in arms.items():
        row = {f"red pool from {pname}": evaluate(a["blue"], env, pool, rng)["recall"] for pname, pool in pools.items()}
        row["held-out APP scam"] = evaluate(a["blue"], env, heldout, rng)["recall"]
        table[f"blue from {bname}"] = row
        print(bname, json.dumps(row), flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "cross_eval.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/exp1")
    main(ap.parse_args().out)
