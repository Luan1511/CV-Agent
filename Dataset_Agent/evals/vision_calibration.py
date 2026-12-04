"""Calibrate the SigLIP relevance threshold and sanity-check detector boxes on COCO train2017.

Positives contain a labelled motorcycle; negatives contain bicycles, cars, dogs or people but no
motorcycle (the hardest realistic confusions). COCO val2017 is not touched: the Lab tests on it.

python -m evals.vision_calibration --n 60 [--detectors]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path

from src.core.terms import resolve_terms
from src.sources.http import client
from src.sources.reference import COCO_IMAGE, ReferenceAdapter
from src.vision import boxes as B
from src.vision.relevance import RelevanceModel, decide, prompts

DATA = Path(__file__).resolve().parents[1] / "data"


async def download(entries):
    async with client() as http:
        async def one(entry):
            reply = await http.get(COCO_IMAGE.format(file=entry["file"]))
            reply.raise_for_status()
            return entry, reply.content
        results = await asyncio.gather(*(one(e) for e in entries), return_exceptions=True)
    return [item for item in results if not isinstance(item, Exception)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--detectors", action="store_true")
    args = parser.parse_args()
    reference = ReferenceAdapter(DATA)
    positives_all = json.loads(reference._coco_index(["motorcycle"]).read_text())
    moto_ids = {entry["id"] for entry in positives_all}
    negatives_all = [e for e in json.loads(reference._coco_index(["bicycle", "car", "dog", "person"]).read_text())
                     if e["id"] not in moto_ids]
    rng = random.Random(7)
    positives = asyncio.run(download(rng.sample(positives_all[len(positives_all) // 2:], args.n)))
    negatives = asyncio.run(download(rng.sample(negatives_all, args.n)))
    terms = resolve_terms({"classes": ["motorcycle"]})
    texts, owners = prompts(terms)
    model = RelevanceModel()
    pos_p, pos_l = model.raw([data for _, data in positives], texts)
    neg_p, neg_l = model.raw([data for _, data in negatives], texts)
    print("prompts:", texts)
    for threshold in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
        tp = sum(decide(p, l, owners, threshold).status == "relevant" for p, l in zip(pos_p, pos_l))
        fp = sum(decide(p, l, owners, threshold).status == "relevant" for p, l in zip(neg_p, neg_l))
        unc_p = sum(decide(p, l, owners, threshold).status == "uncertain" for p, l in zip(pos_p, pos_l))
        unc_n = sum(decide(p, l, owners, threshold).status == "uncertain" for p, l in zip(neg_p, neg_l))
        print(f"threshold {threshold:<6} recall {tp}/{len(positives)}  false-accept {fp}/{len(negatives)}"
              f"  uncertain pos {unc_p} neg {unc_n}")
    if args.detectors:
        from src.vision.detectors import Detectors

        detectors = Detectors()
        sample = positives[:20]
        found = detectors.detect([data for _, data in sample], terms)
        for name in ("gdino", "owl"):
            tp = fp = fn = 0
            for (entry, _), result in zip(sample, found):
                truth = [b for _, *values in entry["boxes"]
                         if (b := B.convert("motorcycle", values, "xywh", entry["w"], entry["h"]))]
                matched = len(B.match(result[name], truth))
                tp += matched
                fp += len(result[name]) - matched
                fn += len(truth) - matched
            print(f"{name}: tp {tp} fp {fp} fn {fn}  precision {tp / max(1, tp + fp):.2f} recall {tp / max(1, tp + fn):.2f}")
        agree = [B.disagreement(r["gdino"], r["owl"]) for r in found]
        print("mean gdino/owl disagreement", round(sum(agree) / len(agree), 3))
        from src.vision.relevance import RelevanceChecker

        checker = RelevanceChecker(model, detectors=detectors, use_nim=False)
        pos = asyncio.run(checker.check([data for _, data in positives], terms))
        neg = asyncio.run(checker.check([data for _, data in negatives], terms))
        print(f"two-stage (threshold {model.threshold}): recall "
              f"{sum(v.status == 'relevant' for v in pos)}/{len(pos)}  false-accept "
              f"{sum(v.status == 'relevant' for v in neg)}/{len(neg)}")


if __name__ == "__main__":
    main()
