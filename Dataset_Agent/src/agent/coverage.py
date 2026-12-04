"""How far the dataset is from its goal, per class and per source."""
from __future__ import annotations

from src.agent.spec import DatasetSpec, RunConfig


def coverage(spec: DatasetSpec, counts: dict, config: RunConfig) -> dict:
    per_class = {}
    for name in spec.classes:
        got = counts["per_class"].get(name, {"accepted": 0, "review": 0})
        per_class[name] = {"accepted": got["accepted"], "review": got["review"], "target": spec.per_class,
                           "missing": max(0, spec.per_class - got["accepted"])}
    accepted_total = counts["status"].get("accepted", 0)
    shares = {key: round(value / accepted_total, 3) for key, value in counts["per_source"].items()} if accepted_total else {}
    return {
        "per_class": per_class,
        "missing": {name: item["missing"] for name, item in per_class.items() if item["missing"]},
        "done": all(item["missing"] == 0 for item in per_class.values()),
        "accepted": accepted_total,
        "review": counts["status"].get("review", 0),
        "rejected": counts["status"].get("rejected", 0),
        "source_share": shares,
        "dominant": [key for key, share in shares.items()
                     if share > config.budget.max_share_per_source and accepted_total >= 20],
    }
