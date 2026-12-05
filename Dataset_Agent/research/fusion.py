"""Turn cached labeler predictions into one label set: the labeling *policies* of RQ-A.

A policy spec is ``<rule>:<labeler>[@thr]+<labeler>[@thr]...``:

* ``single:gdino_tiny``                  one labeler at its operating threshold
* ``vote1:a+b+c``                         union: keep every object any labeler found
* ``vote2:a+b+c``                         keep objects found by at least 2 labelers (k-of-n)
* ``vote2:gdino_tiny@0.3+owlv2@0.2``     thresholds can be overridden per labeler

Objects are clusters of same-class boxes from different labelers that overlap (IoU ≥ 0.5 with
the running cluster box). The kept box is the score-weighted mean of its members (plain mean when
a member has no score), i.e. weighted box fusion. ``agent`` reproduces the current Dataset Agent
rule: Grounding DINO tiny + OWLv2, both must agree, average box.
"""
from __future__ import annotations

from research.common import iou_xyxy, label_set
from research.labelers import LABELERS, read_raw

NAMED = {
    "agent": "vote2:gdino_tiny+owlv2",
    "union_all": "vote1:" + "+".join(LABELERS),
    "vote2_all": "vote2:" + "+".join(LABELERS),
    "vote3_all": "vote3:" + "+".join(LABELERS),
    "vote4_all": "vote4:" + "+".join(LABELERS),
    **{f"single_{name}": f"single:{name}" for name in LABELERS},
}


def parse(spec: str) -> tuple[int, list[tuple[str, float | None]]]:
    spec = NAMED.get(spec, spec)
    rule, _, members = spec.partition(":")
    labelers = []
    for part in members.split("+"):
        name, _, threshold = part.partition("@")
        if name not in LABELERS:
            raise ValueError(f"Unknown labeler {name!r} in {spec!r}")
        labelers.append((name, float(threshold) if threshold else LABELERS[name][3]))
    if rule == "single":
        if len(labelers) != 1:
            raise ValueError("single: takes exactly one labeler")
        return 1, labelers
    if rule.startswith("vote") and rule[4:].isdigit() and 1 <= int(rule[4:]) <= len(labelers):
        return int(rule[4:]), labelers
    raise ValueError(f"Bad policy {spec!r}")


def operating(rows, threshold: float | None, nms: float = 0.6):
    """Rows above the threshold (scoreless rows always pass), per-class NMS."""
    rows = [row for row in rows if threshold is None or row[2] is None or row[2] >= threshold]
    kept = []
    for row in sorted(rows, key=lambda row: -(1.0 if row[2] is None else row[2])):
        if all(row[0] != other[0] or iou_xyxy(row[1], other[1]) < nms for other in kept):
            kept.append(row)
    return kept


def fuse(predictions: list[list[tuple]], k: int, match_iou: float = 0.5) -> list[tuple]:
    """Fuse per-labeler rows ``(category, xyxy, score)`` into ``(category, xyxy, score, votes)``."""
    flat = sorted(((row, index) for index, rows in enumerate(predictions) for row in rows),
                  key=lambda item: -(1.0 if item[0][2] is None else item[0][2]))
    clusters: list[dict] = []
    for (category, box, score), index in flat:
        best, best_iou = None, match_iou
        for cluster in clusters:
            if cluster["category"] == category and index not in cluster["members"]:
                overlap = iou_xyxy(box, cluster["box"])
                if overlap >= best_iou:
                    best, best_iou = cluster, overlap
        if best is None:
            best = {"category": category, "members": {}, "box": box}
            clusters.append(best)
        best["members"][index] = (box, score)
        members = list(best["members"].values())
        weights = [1.0 if s is None else max(s, 1e-3) for _, s in members]
        if any(s is None for _, s in members):
            weights = [1.0] * len(members)
        total = sum(weights)
        best["box"] = tuple(sum(w * b[i] for (b, _), w in zip(members, weights)) / total for i in range(4))
    result = []
    for cluster in clusters:
        votes = len(cluster["members"])
        if votes >= k:
            scores = [s for _, s in cluster["members"].values() if s is not None]
            result.append((cluster["category"], cluster["box"], sum(scores) / len(scores) if scores else None, votes))
    return result


def policy_rows(spec: str, raw: dict[str, dict] | None = None) -> dict[int, list[tuple]]:
    """image id -> fused rows for a policy. ``raw`` caches read_raw() across many policies."""
    k, labelers = parse(spec)
    raw = raw if raw is not None else {}
    for name, _ in labelers:
        if name not in raw:
            raw[name] = read_raw(name)
            if not raw[name]:
                raise FileNotFoundError(f"No cached predictions for {name}; run research.labelers first")
    image_ids = set.intersection(*(set(raw[name]) for name, _ in labelers))
    result = {}
    for image_id in image_ids:
        per_labeler = [operating([(r[0], tuple(r[1:5]), r[5]) for r in raw[name][image_id]], threshold)
                       for name, threshold in labelers]
        result[image_id] = fuse(per_labeler, k)
    return result


def policy_labels(spec: str, gt: dict, raw: dict | None = None) -> dict:
    """COCO label set of a policy over the training images (images every labeler has seen)."""
    rows = policy_rows(spec, raw)
    images = [item for item in gt["images"] if item["id"] in rows]
    boxes = [(image_id, category, box, score) for image_id in sorted(rows)
             for category, box, score, _ in rows[image_id]]
    return label_set(images, boxes, kind="policy", policy=spec, resolved=NAMED.get(spec, spec))
