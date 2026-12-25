"""Red agents v0: evolutionary search over scheme *parameters*.

The strategist interface is pluggable. v0 uses a parametric evolutionary
mutator (no LLM). An LLM strategist can later propose specs through the same
`propose()` interface; it would still emit parameter dicts only.
Bounds keep every scheme economically meaningful (a minimum value moved),
so the attacker cannot 'win' by laundering nothing.
"""
from __future__ import annotations

import numpy as np

EXITS = ["EXCHANGE_HOUSE", "VA_RAMP", "SWIFT", "CARD"]

SPACE = {
    "structuring": dict(n_splits=(3, 15), split_lo=(0.5, 0.95), split_hi=(0.55, 0.99), gap_days=(0.2, 6.0),
                        account_age_days=(5, 2500), cover_level=(0.0, 1.0)),
    "mule_fan_in_out": dict(n_mules=(2, 12), deposits_per_mule=(2, 10), deposit_aed=(1_000, 15_000),
                            hop_delay_days=(0.1, 10.0), account_age_days=(5, 2500), cover_level=(0.0, 1.0)),
    "rapid_pass_through": dict(n_cycles=(2, 12), amount_aed=(10_000, 150_000), hold_hours=(0.5, 120),
                               account_age_days=(5, 2500), cover_level=(0.0, 1.0)),
    "app_scam": dict(n_victims=(1, 8), amount_aed=(3_000, 60_000), hold_hours=(0.5, 96), account_age_days=(5, 2500), cover_level=(0.0, 1.0)),
}
INT_KEYS = {"n_splits", "n_mules", "deposits_per_mule", "n_cycles", "n_victims", "account_age_days"}
MIN_VALUE_AED = 100_000

TEXTBOOK = {
    "structuring": dict(n_splits=8, split_lo=0.85, split_hi=0.98, gap_days=0.5, account_age_days=30,
                        exit_channel="EXCHANGE_HOUSE", cover_level=0.0),
    "mule_fan_in_out": dict(n_mules=6, deposits_per_mule=5, deposit_aed=5_000, hop_delay_days=0.5,
                            account_age_days=20, exit_channel="VA_RAMP", cover_level=0.0),
    "rapid_pass_through": dict(n_cycles=6, amount_aed=60_000, hold_hours=3, account_age_days=40,
                               exit_channel="SWIFT", cover_level=0.0),
    "app_scam": dict(n_victims=4, amount_aed=25_000, hold_hours=2, new_device=True, account_age_days=15,
                     exit_channel="VA_RAMP", cover_level=0.0),
}


def _fix(spec: dict) -> dict:
    for k in INT_KEYS & spec.keys():
        spec[k] = int(round(spec[k]))
    if spec["typology"] == "structuring" and spec["split_hi"] <= spec["split_lo"]:
        spec["split_hi"] = min(0.99, spec["split_lo"] + 0.05)
    return spec


def textbook(typology: str) -> dict:
    return _fix({"typology": typology, **TEXTBOOK[typology]})


def random_spec(typology: str, rng: np.random.Generator) -> dict:
    s = {"typology": typology, "exit_channel": rng.choice(EXITS)}
    for k, (lo, hi) in SPACE[typology].items():
        s[k] = rng.uniform(lo, hi)
    if typology == "app_scam":
        s["new_device"] = bool(rng.random() < 0.5)
    return _fix(s)


def mutate(spec: dict, rng: np.random.Generator, scale: float = 0.25) -> dict:
    s = dict(spec)
    for k, (lo, hi) in SPACE[s["typology"]].items():
        if rng.random() < 0.6:
            s[k] = float(np.clip(s[k] + rng.normal(0, scale * (hi - lo)), lo, hi))
    if rng.random() < 0.2:
        s["exit_channel"] = rng.choice(EXITS)
    if s["typology"] == "app_scam" and rng.random() < 0.2:
        s["new_device"] = not s["new_device"]
    return _fix(s)


class EvolutionaryRed:
    """Keeps an elite pool per typology; fitness = AED value that evaded the blue stack."""

    def __init__(self, typologies, rng, pop=24, elite=6):
        self.rng, self.pop, self.elite = rng, pop, elite
        self.pool = {t: [textbook(t)] + [random_spec(t, rng) for _ in range(pop - 1)] for t in typologies}

    def evolve(self, fitness_fn, generations=3):
        for t, pool in self.pool.items():
            for _ in range(generations):
                scored = sorted(((fitness_fn(s), i, s) for i, s in enumerate(pool)), key=lambda x: -x[0])
                elites = [s for _, _, s in scored[: self.elite]]
                children = [mutate(elites[self.rng.integers(len(elites))], self.rng)
                            for _ in range(self.pop - self.elite - 2)]
                pool = elites + children + [random_spec(t, self.rng) for _ in range(2)]
            self.pool[t] = pool
        return self.pool
