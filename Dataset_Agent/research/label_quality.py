"""Label quality of a label set against ground truth, in the same units as research.noise.

Error profile (every rate is a fraction of the N non-crowd ground-truth boxes, like noise rates):
* missing       ground-truth boxes with no same-class label at IoU ≥ 0.5
* class         labels that hit (IoU ≥ 0.5) a box of another class and no box of their own
* localization  labels of the right class whose best IoU is in [0.1, 0.5)
* spurious      labels overlapping nothing of their class (IoU < 0.1), duplicates included
Labels mostly inside a COCO crowd region are ignored, as COCOeval does.

Distribution shift (what a policy keeps vs. the truth): recall per size bucket, per border
truncation, per crowdedness, and a KS test between kept and true box areas.

    python -m research.label_quality            # all cached labelers, named policies, subsets
"""
from __future__ import annotations

import argparse
import itertools
import math
from collections import defaultdict

from research.common import (CATEGORY_NAME, gt_train_file, ioa_xyxy, iou_xyxy, load_json, paths, save_json,
                             size_bucket, to_xyxy)


def _truth(gt: dict, image_ids=None):
    sizes = {item["id"]: (item["width"], item["height"]) for item in gt["images"]}
    objects, crowds = defaultdict(list), defaultdict(list)
    for ann in gt["annotations"]:
        if image_ids is not None and ann["image_id"] not in image_ids:
            continue
        box = to_xyxy(ann["bbox"])
        (crowds if ann.get("iscrowd") else objects)[ann["image_id"]].append({"box": box, "category": ann["category_id"]})
    for image_id, items in objects.items():
        width, height = sizes[image_id]
        for index, item in enumerate(items):
            x1, y1, x2, y2 = item["box"]
            item.update(key=(image_id, index), bucket=size_bucket((x2 - x1) * (y2 - y1)),
                        truncated=x1 <= 2 or y1 <= 2 or x2 >= width - 2 or y2 >= height - 2,
                        crowded=len(items) >= 6)
    return objects, crowds


def match_image(labels, objects, crowds, iou=0.5):
    """Greedy same-class matching. Returns (matched object keys -> IoU, label error kinds)."""
    order = sorted(range(len(labels)), key=lambda i: -(labels[i][2] if labels[i][2] is not None else 1.0))
    matched, errors = {}, []
    for i in order:
        category, box = labels[i][0], labels[i][1]
        best, best_iou = None, iou
        for item in objects:
            if item["category"] == category and item["key"] not in matched:
                overlap = iou_xyxy(box, item["box"])
                if overlap >= best_iou:
                    best, best_iou = item, overlap
        if best is not None:
            matched[best["key"]] = best_iou
            continue
        if any(ioa_xyxy(box, crowd["box"]) >= 0.5 for crowd in crowds):
            continue
        own = max((iou_xyxy(box, item["box"]) for item in objects if item["category"] == category), default=0.0)
        other = max((iou_xyxy(box, item["box"]) for item in objects if item["category"] != category), default=0.0)
        if own >= 0.5:
            errors.append("spurious")        # duplicate of an object already labelled
        elif other >= 0.5:
            errors.append("class")
        elif own >= 0.1:
            errors.append("localization")
        else:
            errors.append("spurious")
    return matched, errors


def _ks(a, b):
    from scipy.stats import ks_2samp

    if not a or not b:
        return None
    result = ks_2samp(a, b)
    return {"statistic": round(float(result.statistic), 4), "p": float(result.pvalue)}


def evaluate(rows: dict[int, list[tuple]], gt: dict) -> dict:
    """``rows``: image id -> [(category, xyxy, score, ...)] over the images to judge."""
    objects, crowds = _truth(gt, set(rows))
    total = sum(len(items) for items in objects.values())
    errors = defaultdict(int)
    hit = {}
    kept_areas = []
    labels = 0
    for image_id, items in rows.items():
        labels += len(items)
        matched, kinds = match_image(items, objects.get(image_id, []), crowds.get(image_id, []))
        hit.update(matched)
        for kind in kinds:
            errors[kind] += 1
        kept_areas += [(b[2] - b[0]) * (b[3] - b[1]) for _, b, *_ in items]
    every = [item for items in objects.values() for item in items]

    def recall(group):
        group = list(group)
        return round(sum(item["key"] in hit for item in group) / len(group), 4) if group else None

    tp = len(hit)
    precision = tp / labels if labels else 0.0
    rec = tp / total if total else 0.0
    ious = sorted(hit.values())
    return {
        "images": len(rows), "gt_boxes": total, "labels": labels, "tp": tp,
        "precision": round(precision, 4), "recall": round(rec, 4),
        "f1": round(2 * precision * rec / (precision + rec), 4) if precision + rec else 0.0,
        "profile": {"missing": round((total - tp) / total, 4) if total else 0.0,
                    **{kind: round(errors[kind] / total, 4) if total else 0.0
                       for kind in ("spurious", "localization", "class")}},
        "tp_iou": {"mean": round(sum(ious) / len(ious), 4) if ious else None,
                   "below_075": round(sum(v < 0.75 for v in ious) / len(ious), 4) if ious else None},
        "recall_by": {
            "size": {b: recall(i for i in every if i["bucket"] == b) for b in ("small", "medium", "large")},
            "truncated": {str(t): recall(i for i in every if i["truncated"] == t) for t in (False, True)},
            "crowded": {str(c): recall(i for i in every if i["crowded"] == c) for c in (False, True)},
            "class": {CATEGORY_NAME[c]: recall(i for i in every if i["category"] == c) for c in CATEGORY_NAME},
        },
        "area_ks": _ks(kept_areas, [(i["box"][2] - i["box"][0]) * (i["box"][3] - i["box"][1]) for i in every]),
    }


def error_correlation(per_labeler: dict[str, dict[int, list]], gt: dict) -> dict:
    """Do labelers miss the same objects and hallucinate the same boxes?

    miss_lift[A][B] = P(B misses | A misses) / P(B misses): 1 means independent errors.
    agreed_wrong[A][B] = share of A's wrong labels that B also produced (same class, IoU ≥ 0.5).
    """
    names = list(per_labeler)
    image_ids = set.intersection(*(set(rows) for rows in per_labeler.values()))
    objects, crowds = _truth(gt, image_ids)
    missed, wrong = {}, {}
    for name in names:
        missed[name], wrong[name] = set(), []
        for image_id in image_ids:
            items = per_labeler[name][image_id]
            matched, _ = match_image(items, objects.get(image_id, []), crowds.get(image_id, []))
            missed[name] |= {item["key"] for item in objects.get(image_id, []) if item["key"] not in matched}
            for category, box, *_ in items:
                truth = [o for o in objects.get(image_id, []) if o["category"] == category]
                if not any(iou_xyxy(box, o["box"]) >= 0.5 for o in truth) and \
                        not any(ioa_xyxy(box, c["box"]) >= 0.5 for c in crowds.get(image_id, [])):
                    wrong[name].append((image_id, category, box))
    total = sum(len(items) for items in objects.values())
    lift, phi, agreed = {}, {}, {}
    for a in names:
        lift[a], phi[a], agreed[a] = {}, {}, {}
        for b in names:
            if a == b:
                continue
            pa, pb = len(missed[a]) / total, len(missed[b]) / total
            both = len(missed[a] & missed[b]) / total
            lift[a][b] = round(both / pa / pb, 3) if pa and pb else None
            denominator = math.sqrt(pa * (1 - pa) * pb * (1 - pb))
            phi[a][b] = round((both - pa * pb) / denominator, 3) if denominator else None
            shared = sum(any(row[0] == category and iou_xyxy(row[1], box) >= 0.5 for row in per_labeler[b][image_id])
                         for image_id, category, box in wrong[a])
            agreed[a][b] = round(shared / len(wrong[a]), 3) if wrong[a] else None
    return {"labelers": names, "gt_boxes": total,
            "miss_rate": {n: round(len(missed[n]) / total, 4) for n in names},
            "miss_lift": lift, "miss_phi": phi, "agreed_wrong": agreed}


def subset_study(raw: dict, gt: dict, names: list[str]) -> list[dict]:
    """Every subset of ≥ 2 labelers with k = 2 and k = majority: does adding a labeler help?"""
    from research.fusion import policy_rows

    single = {name: evaluate(policy_rows(f"single:{name}", raw), gt) for name in names}
    correlation = error_correlation({n: policy_rows(f"single:{n}", raw) for n in names}, gt)
    rows = []
    for size in range(2, len(names) + 1):
        for members in itertools.combinations(names, size):
            pairs = [(a, b) for a, b in itertools.combinations(members, 2)]
            lifts = [correlation["miss_lift"][a][b] for a, b in pairs if correlation["miss_lift"][a][b] is not None]
            agreed = [v for a, b in pairs for v in (correlation["agreed_wrong"][a][b], correlation["agreed_wrong"][b][a])
                      if v is not None]
            for k in sorted({2, size // 2 + 1}):
                if k > size:
                    continue
                result = evaluate(policy_rows(f"vote{k}:" + "+".join(members), raw), gt)
                best = max(single[m]["f1"] for m in members)
                rows.append({
                    "members": list(members), "k": k, "size": size,
                    "precision": result["precision"], "recall": result["recall"], "f1": result["f1"],
                    "profile": result["profile"], "best_single_f1": best, "gain_f1": round(result["f1"] - best, 4),
                    "mean_single_f1": round(sum(single[m]["f1"] for m in members) / size, 4),
                    "mean_miss_lift": round(sum(lifts) / len(lifts), 4) if lifts else None,
                    "mean_agreed_wrong": round(sum(agreed) / len(agreed), 4) if agreed else None,
                    "families": len({m.split("_")[0] for m in members}),
                })
    return rows


def threshold_sweep(raw: dict, gt: dict, name: str) -> list[dict]:
    from research.fusion import policy_rows

    out = []
    for threshold in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6):
        result = evaluate(policy_rows(f"single:{name}@{threshold}", raw), gt)
        out.append({"threshold": threshold, **{k: result[k] for k in ("precision", "recall", "f1", "profile")}})
    return out


def main():
    from research.fusion import NAMED, policy_rows
    from research.labelers import LABELERS, read_raw

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt", default=str(gt_train_file()), help="Ground truth to judge against (COCO JSON)")
    parser.add_argument("--no-subsets", action="store_true")
    parser.add_argument("--out", default=str(paths()["reports"] / "rqa_label_quality.json"))
    args = parser.parse_args()
    gt = load_json(args.gt)
    raw = {name: read_raw(name) for name in LABELERS}
    names = [name for name, rows in raw.items() if rows]
    if not names:
        parser.exit(1, "No labeler predictions cached yet.\n")
    print(f"Labelers with predictions: {', '.join(names)}")
    report = {"labelers": names, "policies": {}, "thresholds": {}}
    for policy, spec in NAMED.items():
        try:
            report["policies"][policy] = {"spec": spec, **evaluate(policy_rows(policy, raw), gt)}
        except (FileNotFoundError, ValueError):
            continue
        result = report["policies"][policy]
        print(f"  {policy:22s} P {result['precision']:.3f} R {result['recall']:.3f} F1 {result['f1']:.3f} "
              f"profile {result['profile']}")
    for name in names:
        if LABELERS[name][3] is not None:
            report["thresholds"][name] = threshold_sweep(raw, gt, name)
    if len(names) >= 2:
        report["correlation"] = error_correlation({n: policy_rows(f"single:{n}", raw) for n in names}, gt)
        if not args.no_subsets:
            report["subsets"] = subset_study(raw, gt, names)
    save_json(args.out, report)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
