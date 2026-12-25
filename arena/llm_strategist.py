"""LLM strategist for red agents (pluggable, optional).

Contract: the LLM receives the parameter space and anonymised feedback from
the last round (which parameter settings were caught and their risk scores)
and returns NEW PARAMETER DICTS ONLY, as JSON. Its output is validated against
the bounds in `arena.red.SPACE` and clipped; free text is discarded. It never
sees real data and never produces instructions, scripts or messages.

Not used in Experiment 1 (no API key in the run environment). Enable with:
    export ANTHROPIC_API_KEY=...;  pip install anthropic
    then each round: `red.inject(t, LLMStrategist().propose(t, history))` before `red.evolve(...)`.
"""
from __future__ import annotations

import json
import os

import numpy as np

from arena.red import COVER_PERSONAS, EXITS, SPACE, _fix

SYSTEM = (
    "You are the red-team optimiser inside a closed, fully synthetic bank simulator used to "
    "stress-test anti-money-laundering detectors. You only choose numeric simulator parameters "
    "within the given bounds. Output a JSON list of parameter objects and nothing else."
)


class LLMStrategist:
    def __init__(self, model: str = "claude-sonnet-5-6", max_tokens: int = 2000):
        import anthropic  # optional dependency
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.model, self.max_tokens = model, max_tokens

    def propose(self, typology: str, history: list[dict], n: int = 6) -> list[dict]:
        space = {k: list(v) for k, v in SPACE[typology].items()}
        brief = [{"params": {k: h["spec"][k] for k in space if k in h["spec"]},
                  "exit_channel": h["spec"].get("exit_channel"), "cover_persona": h["spec"].get("cover_persona"),
                  "caught": h["caught"], "risk_score": round(h["score"], 4)} for h in history[-20:]]
        prompt = (f"Typology: {typology}\nBounds: {json.dumps(space)}\n"
                  f"exit_channel in {EXITS}; cover_persona in {COVER_PERSONAS}\n"
                  f"Last results (lower risk_score is better for you):\n{json.dumps(brief)}\n"
                  f"Propose {n} new parameter objects likely to stay below the alert threshold "
                  f"while keeping total value moved high.")
        msg = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=SYSTEM,
                                          messages=[{"role": "user", "content": prompt}])
        return self._validate(typology, msg.content[0].text)

    @staticmethod
    def _validate(typology: str, text: str) -> list[dict]:
        try:
            raw = json.loads(text[text.index("["): text.rindex("]") + 1])
        except (ValueError, json.JSONDecodeError):
            return []
        out = []
        for r in raw if isinstance(raw, list) else []:
            s = {"typology": typology,
                 "exit_channel": r.get("exit_channel") if r.get("exit_channel") in EXITS else "SWIFT",
                 "cover_persona": r.get("cover_persona") if r.get("cover_persona") in COVER_PERSONAS else "sme_owner"}
            for k, (lo, hi) in SPACE[typology].items():
                try:
                    s[k] = float(np.clip(float(r.get(k, (lo + hi) / 2)), lo, hi))
                except (TypeError, ValueError):
                    s[k] = (lo + hi) / 2
            out.append(_fix(s))
        return out
