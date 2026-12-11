"""RQ-C: how much human labeling does a detector need when the agent labels the rest?

Strategies (grid conditions), with the human cost each one pays on the training pool:

* ``clean``                         every pool image hand-labelled (upper bound)
* ``manual:<k>``                    only k images hand-labelled, train on those k
* ``policy:<name>``                 one fixed fusion policy, no human labels
* ``calib:<k>``                     hand-label k images; on them measure each candidate policy's error
                                    profile; pick the policy whose profile the target detector family
                                    is least sensitive to (RQ-B sensitivities, measured on COCO);
                                    train on the k human labels + that policy on the rest
* ``calib:<k>:review<R>:targeted``  + a human fixes R more images, chosen by expected harm: labeler
                                    class conflicts, objects the policy dropped, and objects it kept on
                                    thin evidence, each weighted by the family's sensitivity to that
                                    error type
* ``calib:<k>:review<R>:random``    + R random images fixed (control for the targeting)

Image subsets depend on the run seed; ``manual:k`` and ``calib:k`` share the same k images.

    python -m research.practical report        # reports/practical.md + practical_cost.png
"""
from __future__ import annotations

import os
import random
from pathlib import Path

from research.common import DOMAIN, SHARED, iou_xyxy, label_set, load_json, paths, save_json, training_boxes
from research.noise import NOISE_TYPES

CANDIDATES = ["agent", "single_gdino_base", "union_all", "vote2_all", "vote3_all"]
COST_UNIT = "images"


def sensitivity_file() -> Path:
    return Path(os.getenv("RESEARCH_SENSITIVITY", str(SHARED / "reports" / "analysis.json")))


def sensitivities(family: str) -> dict[str, float]:
    """Relative AP drop per unit rate of each error type for ``family`` (negative numbers)."""
    data = load_json(sensitivity_file())["sensitivity"]
    if family not in data:
        raise KeyError(f"No RQ-B sensitivity for {family} in {sensitivity_file()}")
    return {kind: data[family][kind]["mean"] for kind in NOISE_TYPES}


def calibration_ids(gt: dict, k: int, seed: int) -> list[int]:
    ids = sorted(item["id"] for item in gt["images"])
    return sorted(random.Random(f"calib:{seed}").sample(ids, k))


def _rows_to_labels(gt: dict, per_image: dict[int, list[tuple]], **info) -> dict:
    rows = [(image_id, category, box, None) for image_id in sorted(per_image) for category, box in per_image[image_id]]
    images = [item for item in gt["images"] if item["id"] in per_image]
    return label_set(images, rows, **info)


def _gt_rows(gt: dict, ids) -> dict[int, list[tuple]]:
    boxes = training_boxes(gt)
    return {image_id: [(category, box) for box, category in boxes[image_id]] for image_id in ids}


def manual(gt: dict, k: int, seed: int) -> dict:
    ids = calibration_ids(gt, k, seed)
    return _rows_to_labels(gt, _gt_rows(gt, ids), kind="manual", human_images=k, seed=seed,
                           human_boxes=sum(map(len, _gt_rows(gt, ids).values())))


def choose_policy(gt: dict, raw: dict, ids: list[int], family: str) -> tuple[str, list[dict]]:
    """Predicted relative AP drop of every candidate from its error profile on the k human images."""
    from research.fusion import policy_rows
    from research.label_quality import evaluate

    slopes = sensitivities(family)
    table = []
    for name in CANDIDATES:
        rows = policy_rows(name, raw)
        profile = evaluate({i: rows[i] for i in ids}, gt)["profile"]
        table.append({"policy": name, "profile": profile,
                      "predicted_drop": sum(slopes[kind] * profile[kind] for kind in NOISE_TYPES)})
    best = max(table, key=lambda row: row["predicted_drop"])
    return best["policy"], table


def harm_scores(raw: dict, chosen: str, family: str, image_ids) -> dict[int, float]:
    """Expected training harm of each image's auto labels, from labeler disagreement only (no GT)."""
    from research.fusion import fuse, operating, policy_rows
    from research.labelers import LABELERS

    slopes = {kind: abs(value) for kind, value in sensitivities(family).items()}
    names = list(LABELERS)
    kept = policy_rows(chosen, raw)
    scores = {}
    for image_id in image_ids:
        per_labeler = [operating([(r[0], tuple(r[1:5]), r[5]) for r in raw[name][image_id]], LABELERS[name][3])
                       for name in names]
        clusters = fuse(per_labeler, 1)                       # every object any labeler saw
        policy_boxes = kept.get(image_id, [])
        dropped = marginal = conflicts = 0.0
        for index, (category, box, _, votes) in enumerate(clusters):
            share = votes / len(names)
            if any(row[0] == category and iou_xyxy(row[1], box) >= 0.5 for row in policy_boxes):
                marginal += 1 - share                         # kept on thin evidence → maybe spurious
            else:
                dropped += share                              # several labelers saw it → maybe missed
            conflicts += sum(1 for other, obox, _, _ in clusters[index + 1:]
                             if other != category and iou_xyxy(box, obox) >= 0.5)
        scores[image_id] = (slopes["class"] * conflicts + slopes["missing"] * dropped + slopes["spurious"] * marginal)
    return scores


def calibrated(gt: dict, k: int, seed: int, family: str, review: int = 0, mode: str = "targeted") -> dict:
    from research.fusion import policy_rows
    from research.labelers import LABELERS, read_raw

    raw = {name: read_raw(name) for name in LABELERS}
    ids = calibration_ids(gt, k, seed)
    chosen, table = choose_policy(gt, raw, ids, family)
    auto = policy_rows(chosen, raw)
    rest = sorted(set(auto) - set(ids))
    if review:
        if mode == "targeted":
            scores = harm_scores(raw, chosen, family, rest)
            reviewed = sorted(rest, key=lambda i: (-scores[i], i))[:review]
        elif mode == "random":
            reviewed = sorted(random.Random(f"review:{seed}").sample(rest, review))
        else:
            raise ValueError(f"Unknown review mode {mode}")
    else:
        reviewed = []
    human = sorted(set(ids) | set(reviewed))
    per_image = {**{i: [(c, b) for c, b, *_ in auto[i]] for i in rest}, **_gt_rows(gt, human)}
    return _rows_to_labels(gt, per_image, kind="calibrated", family=family, seed=seed, chosen=chosen,
                           candidates=table, calibration_images=k, reviewed_images=len(reviewed), review_mode=mode,
                           human_images=len(human), human_boxes=sum(map(len, _gt_rows(gt, human).values())))


def build(condition: str, gt: dict, seed: int, family: str) -> dict:
    parts = condition.split(":")
    if parts[0] == "manual":
        return manual(gt, int(parts[1]), seed)
    if parts[0] == "calib":
        review, mode = 0, "targeted"
        if len(parts) == 4 and parts[2].startswith("review"):
            review, mode = int(parts[2][6:]), parts[3]
        return calibrated(gt, int(parts[1]), seed, family, review, mode)
    raise ValueError(f"Not a practical condition: {condition}")


def human_cost(condition: str, info: dict, pool: int) -> tuple[int, int | None]:
    if condition == "clean":
        return pool, info.get("gt_boxes")
    if condition.startswith("policy:"):
        return 0, 0
    return info.get("human_images", 0), info.get("human_boxes")


# ---------------------------------------------------------------- report

def report() -> str:
    import numpy as np

    from research.common import gt_train_file

    pool = len(load_json(gt_train_file())["images"])
    rows = {}
    for file in sorted(paths()["runs"].glob("*/*/s*/metrics.json")):
        data = load_json(file)
        key = (data["family"], data["condition"])
        cost = human_cost(data["condition"], data.get("label_info", {}), pool)
        rows.setdefault(key, {"ap": [], "ap50": [], "ap_small": [], "cost": cost, "chosen": []})
        for metric in ("ap", "ap50", "ap_small"):
            rows[key][metric].append(data["test"][metric])
        if data.get("label_info", {}).get("chosen"):
            rows[key]["chosen"].append(data["label_info"]["chosen"])
    lines = [f"# RQ-C: AP theo công gán nhãn của người ({DOMAIN})", "",
             f"Kho train {pool} ảnh; công người tính bằng số ảnh (và số khung) người phải gán hoặc sửa.", ""]
    summary = {}
    for family in sorted({f for f, _ in rows}):
        clean = rows.get((family, "clean"))
        clean_ap = float(np.mean(clean["ap"])) if clean else None
        lines += [f"## {family}", "", "| chiến lược | ảnh người làm | khung người làm | AP | % so với gán tay hết | AP50 | AP_small | seeds | chính sách được chọn |",
                  "|---|---|---|---|---|---|---|---|---|"]
        mine = sorted(((c, r) for (f, c), r in rows.items() if f == family), key=lambda item: (item[1]["cost"][0], -np.mean(item[1]["ap"])))
        for condition, r in mine:
            ap = np.mean(r["ap"])
            std = np.std(r["ap"], ddof=1) if len(r["ap"]) > 1 else 0.0
            share = f"{ap / clean_ap * 100:.0f}%" if clean_ap else "–"
            chosen = ", ".join(sorted(set(r["chosen"]))) or "–"
            lines.append(f"| {condition} | {r['cost'][0]} | {r['cost'][1] if r['cost'][1] is not None else '–'} | {ap * 100:.1f} ± {std * 100:.1f} | "
                         f"{share} | {np.mean(r['ap50']) * 100:.1f} | {np.mean(r['ap_small']) * 100:.1f} | {len(r['ap'])} | {chosen} |")
            summary[f"{family}|{condition}"] = {"ap": float(ap), "std": float(std), "human_images": r["cost"][0],
                                                "human_boxes": r["cost"][1], "share_of_clean": float(ap / clean_ap) if clean_ap else None,
                                                "chosen": sorted(set(r["chosen"]))}
        policies = {c.split(":", 1)[1]: np.mean(r["ap"]) for c, r in mine if c.startswith("policy:")}
        if policies:
            oracle = max(policies, key=policies.get)
            lines += ["", f"- Chính sách tốt nhất khi huấn luyện thử tất cả (oracle): **{oracle}** ({policies[oracle] * 100:.1f} AP)"]
            for condition, r in mine:
                if condition.startswith("calib:") and r["chosen"]:
                    picks = [policies.get(name) for name in r["chosen"] if name in policies]
                    if picks:
                        lines.append(f"- {condition}: chọn {', '.join(sorted(set(r['chosen'])))}; "
                                     f"thua oracle {(policies[oracle] - float(np.mean(picks))) * 100:.1f} AP")
        lines.append("")
    _plot(rows)
    save_json(paths()["reports"] / "practical.json", summary)
    text = "\n".join(lines)
    (paths()["reports"] / "practical.md").write_text(text, encoding="utf-8")
    return text


def _plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    families = sorted({f for f, _ in rows})
    if not families:
        return
    fig, axes = plt.subplots(1, len(families), figsize=(6 * len(families), 4.5), squeeze=False)
    for ax, family in zip(axes[0], families):
        for (f, condition), r in rows.items():
            if f != family:
                continue
            marker = "s" if condition.startswith("calib") else "^" if condition.startswith("policy") else "o"
            ax.errorbar(r["cost"][0], np.mean(r["ap"]) * 100, yerr=(np.std(r["ap"], ddof=1) * 100 if len(r["ap"]) > 1 else 0),
                        marker=marker, capsize=3, linestyle="none")
            ax.annotate(condition.replace("policy:", "").replace("review", "r"), (r["cost"][0], np.mean(r["ap"]) * 100),
                        fontsize=7, xytext=(4, 2), textcoords="offset points")
        ax.set_xscale("symlog", linthresh=50)
        ax.set_xlabel("images labelled or fixed by a human")
        ax.set_ylabel("test AP")
        ax.set_title(family)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(paths()["reports"] / "practical_cost.png", dpi=150)
    plt.close(fig)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["report"])
    parser.parse_args()
    print(report())


if __name__ == "__main__":
    main()
