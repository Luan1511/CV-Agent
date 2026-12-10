"""CPU checks of the RQ-A / RQ-B building blocks on synthetic labels."""
import json
import random

import pytest

from research import fusion, label_quality, labelers, noise
from research.common import CATEGORIES, PARTNER_ID, iou_xyxy, training_boxes


def synthetic_gt(images=40, seed=0):
    rng = random.Random(seed)
    data = {"images": [], "annotations": [], "categories": CATEGORIES}
    for image_id in range(1, images + 1):
        data["images"].append({"id": image_id, "file_name": f"x/{image_id}.jpg", "width": 640, "height": 480})
        for column in range(3):
            x, y = 20 + column * 200, rng.uniform(20, 300)
            data["annotations"].append({"id": len(data["annotations"]) + 1, "image_id": image_id,
                                        "category_id": rng.randint(1, 6), "bbox": [x, y, 120, 100],
                                        "area": 12000, "iscrowd": 0})
    return data


@pytest.mark.parametrize("kind", noise.NOISE_TYPES)
def test_noise_changes_the_requested_share_of_boxes(kind):
    gt = synthetic_gt()
    total = len(gt["annotations"])
    noisy = noise.inject(gt, kind, 0.2, seed=1)
    changed = noisy["info"]["changed"]
    assert noisy["info"]["requested"] == round(0.2 * total)
    assert changed == noisy["info"]["requested"]
    if kind == "missing":
        assert len(noisy["annotations"]) == total - changed
    elif kind == "spurious":
        added = [a for a in noisy["annotations"] if a.get("noise") == "spurious"]
        assert len(added) == changed and len(noisy["annotations"]) == total + changed
        truth = training_boxes(gt)
        for ann in added:
            x, y, w, h = ann["bbox"]
            assert all(iou_xyxy((x, y, x + w, y + h), box) < 0.1 for box, _ in truth[ann["image_id"]])
    else:
        assert len(noisy["annotations"]) == total
        assert sum(a.get("noise") == kind for a in noisy["annotations"]) == changed
    # The same seed gives the same draw.
    assert noise.inject(gt, kind, 0.2, seed=1)["annotations"] == noisy["annotations"]


def test_localization_noise_stays_in_the_iou_band_and_class_noise_uses_partners():
    gt = synthetic_gt()
    original = {a["id"]: a for a in gt["annotations"]}
    moved = noise.inject(gt, "localization", 0.4, seed=3)
    truth = training_boxes(gt)
    for ann in moved["annotations"]:
        if ann.get("noise"):
            x, y, w, h = ann["bbox"]
            best = max(iou_xyxy((x, y, x + w, y + h), box) for box, _ in truth[ann["image_id"]])
            assert noise.LOCALIZATION_IOU[0] - 0.01 <= best <= noise.LOCALIZATION_IOU[1] + 0.01
    flipped = noise.inject(gt, "class", 0.4, seed=3)
    for before, after in zip(gt["annotations"], flipped["annotations"]):
        assert after["category_id"] in (before["category_id"], PARTNER_ID[before["category_id"]])
    assert original and noise.condition_labels(gt, "clean", 0)["annotations"]


def test_label_quality_profile_matches_injected_noise():
    gt = synthetic_gt(60)
    total = len(gt["annotations"])
    for kind in ("missing", "spurious", "class"):
        noisy = noise.inject(gt, kind, 0.2, seed=2)
        rows = {}
        for ann in noisy["annotations"]:
            x, y, w, h = ann["bbox"]
            rows.setdefault(ann["image_id"], []).append((ann["category_id"], (x, y, x + w, y + h), None))
        for item in gt["images"]:
            rows.setdefault(item["id"], [])
        result = label_quality.evaluate(rows, gt)
        assert result["gt_boxes"] == total
        expected = round(0.2 * total) / total
        if kind == "class":
            assert result["profile"]["missing"] == pytest.approx(expected, abs=0.01)
        assert result["profile"][kind] == pytest.approx(expected, abs=0.01)


def test_fusion_votes_and_agent_policy():
    a = [(1, (0, 0, 100, 100), 0.9), (2, (200, 200, 300, 300), 0.5)]
    b = [(1, (5, 5, 105, 105), 0.8)]
    c = [(1, (2, 0, 98, 100), None), (3, (400, 0, 450, 50), None)]
    assert len(fusion.fuse([a, b, c], 1)) == 3
    kept = fusion.fuse([a, b, c], 2)
    assert len(kept) == 1 and kept[0][0] == 1 and kept[0][3] == 3
    assert fusion.fuse([a, b, c], 3)[0][3] == 3
    # Same class but far apart never fuse; different classes never fuse.
    assert fusion.fuse([[(1, (0, 0, 10, 10), 0.9)], [(2, (0, 0, 10, 10), 0.9)]], 2) == []
    k, members = fusion.parse("agent")
    assert k == 2 and [m for m, _ in members] == ["gdino_tiny", "owlv2"]
    assert members[0][1] == labelers.LABELERS["gdino_tiny"][3]
    assert fusion.parse("vote2:gdino_tiny@0.3+owlv2")[1][0] == ("gdino_tiny", 0.3)
    with pytest.raises(ValueError):
        fusion.parse("vote3:gdino_tiny+owlv2")


def test_policy_labels_from_cached_predictions(tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_WORK", str(tmp_path))
    monkeypatch.setattr("research.common.WORK", tmp_path)
    gt = synthetic_gt(5)
    raw_dir = tmp_path / "labels" / "raw"
    raw_dir.mkdir(parents=True)
    truth = training_boxes(gt)
    for name, shift in (("gdino_tiny", 0), ("owlv2", 4)):
        with (raw_dir / f"{name}.jsonl").open("w") as out:
            for image_id, rows in truth.items():
                boxes = [[c, x1 + shift, y1, x2 + shift, y2, 0.9] for (x1, y1, x2, y2), c in rows]
                boxes.append([1, 600, 400, 630, 470, 0.1])     # below both operating thresholds
                out.write(json.dumps({"image_id": image_id, "boxes": boxes}) + "\n")
    labels = fusion.policy_labels("agent", gt)
    assert len(labels["images"]) == 5
    assert len(labels["annotations"]) == sum(map(len, truth.values()))
    rows = fusion.policy_rows("agent")
    assert label_quality.evaluate(rows, gt)["f1"] == pytest.approx(1.0)
    correlation = label_quality.error_correlation(
        {n: fusion.policy_rows(f"single:{n}") for n in ("gdino_tiny", "owlv2")}, gt)
    assert correlation["miss_rate"]["gdino_tiny"] == 0


def test_class_names_and_qwen_answers_are_parsed():
    assert labelers.class_of("Motorcycles") == 2
    assert labelers.class_of("a red truck") == 4
    assert labelers.class_of("person") is None
    assert labelers.class_of("motorbike") == 2 and labelers.class_of("puppy") == 6
    answer = '```json\n[{"bbox_2d": [1, 2, 30, 40], "label": "dog"}, {"bbox_2d": [5, 6'
    assert labelers.parse_json_list(answer) == [{"bbox_2d": [1, 2, 30, 40], "label": "dog"}]
    assert labelers.parse_json_list("no objects") == []


def test_practical_strategies_pay_only_for_their_human_images(tmp_path, monkeypatch):
    from research import practical

    monkeypatch.setattr("research.common.WORK", tmp_path)
    sensitivity = tmp_path / "analysis.json"
    sensitivity.write_text(json.dumps({"sensitivity": {"yolo": {
        "missing": {"mean": -0.8}, "spurious": {"mean": -0.1}, "localization": {"mean": -0.7}, "class": {"mean": -1.0}}}}))
    monkeypatch.setenv("RESEARCH_SENSITIVITY", str(sensitivity))
    gt = synthetic_gt(30)
    truth = training_boxes(gt)
    raw_dir = tmp_path / "labels" / "raw"
    raw_dir.mkdir(parents=True)
    rng = random.Random(0)
    for index, name in enumerate(labelers.LABELERS):
        with (raw_dir / f"{name}.jsonl").open("w") as out:
            for image_id, rows in truth.items():
                # Each labeler misses a different third of the objects and adds one false box.
                boxes = [[c, *box, 0.9] for n, (box, c) in enumerate(rows) if (n + index) % 3]
                boxes.append([rng.randint(1, 6), 500, 380, 560, 440, 0.9])
                out.write(json.dumps({"image_id": image_id, "boxes": boxes}) + "\n")

    assert practical.calibration_ids(gt, 5, 1) == practical.calibration_ids(gt, 5, 1)
    hand = practical.manual(gt, 5, seed=1)
    assert len(hand["images"]) == 5 and hand["info"]["human_images"] == 5

    calib = practical.calibrated(gt, 5, seed=1, family="yolo")
    assert len(calib["images"]) == 30
    assert calib["info"]["chosen"] in practical.CANDIDATES and calib["info"]["human_images"] == 5
    targeted = practical.calibrated(gt, 5, seed=1, family="yolo", review=4, mode="targeted")
    random_review = practical.calibrated(gt, 5, seed=1, family="yolo", review=4, mode="random")
    assert targeted["info"]["human_images"] == random_review["info"]["human_images"] == 9
    # Human images carry exactly the ground truth.
    ids = set(practical.calibration_ids(gt, 5, 1))
    for image_id in ids:
        got = sorted(a["bbox"] for a in targeted["annotations"] if a["image_id"] == image_id)
        want = sorted([round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)] for (x1, y1, x2, y2), _ in truth[image_id])
        assert got == want
    assert practical.human_cost("policy:agent", {}, 30) == (0, 0)
