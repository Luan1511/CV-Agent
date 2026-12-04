"""Judge pooled sources and report RQ2 metrics.

Grades (per request, per source):
  2 = usable: photos + labels of a requested class in a form the task can use
      (detection: boxes; classification: class labels or boxes)
  1 = partial: photos of the class without usable labels (needs labelling), or the class is only
      named in the title/description
  0 = not usable: no photos, wrong class, unreadable or unreachable

Grades start as ``auto-prelim`` (rules over the inspection evidence below). They are
PRELIMINARY: open judgments.json, check the evidence and set ``"by": "human"`` on grades you
confirm or change — human grades are never overwritten. Metrics: P@5 strict (grade 2),
P@5 lenient (grade ≥ 1), nDCG@5 (gains 0/1/3), irrelevant@5 (share of grade 0), success@5
(at least one usable source).

python -m evals.source_search.report evals/source_search/runs/NAME
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
JUDGMENTS = HERE / "judgments.json"
SYSTEMS = ("baseline", "search_prior", "no_probe", "full", "full_no_ref")
LABELS_OK = {"object_detection": {"bbox"}, "classification": {"class_label", "bbox"},
             "segmentation": {"mask"}, "keypoint": {"bbox"}}


def auto_grade(card: dict, task: str) -> tuple[int, str]:
    mapped = sorted(set((card.get("class_map") or {}).values()))
    probe = card.get("probe") or {}
    if card.get("has_images") is False:
        return 0, "Không có ảnh."
    if card.get("kind") == "image_search":
        if probe.get("rate") is not None and probe["rate"] < 0.25:
            return 0, f"Ảnh tìm được sai lớp ({probe.get('relevant')}/{probe.get('n')})."
        return 1, "Ảnh web đúng chủ đề, chưa có nhãn."
    if mapped and card.get("label_type") in LABELS_OK.get(task, {"bbox"}):
        if probe.get("n") and probe.get("rate") is not None and probe["rate"] < 0.25:
            return 1, f"Nhãn khớp {mapped} nhưng ảnh mẫu ít đúng lớp."
        return 2, f"Có ảnh và nhãn {card.get('label_type')} cho {mapped}."
    if mapped:
        return 1, f"Có lớp {mapped} nhưng kiểu nhãn {card.get('label_type')} không hợp bài toán."
    if card.get("mentions"):
        return 1, f"Tên/mô tả nhắc tới {card['mentions']} nhưng không đọc được nhãn khớp."
    if card.get("status") == "rejected":
        return 0, card.get("reject_reason") or "Bị loại khi kiểm tra."
    return 0, f"Nhãn nguồn không có lớp yêu cầu ({', '.join((card.get('class_names') or [])[:6]) or 'không rõ'})."


def judge(snapshots: list[dict]) -> dict:
    judgments = json.loads(JUDGMENTS.read_text(encoding="utf-8")) if JUDGMENTS.is_file() else {}
    for snap in snapshots:
        table = judgments.setdefault(snap["id"], {})
        for key, card in snap["evidence"].items():
            if table.get(key, {}).get("by") == "human":
                continue
            grade, why = auto_grade(card, snap["task_type"])
            table[key] = {"grade": grade, "by": "auto-prelim", "why": why, "name": card.get("name"),
                          "url": card.get("url")}
    JUDGMENTS.write_text(json.dumps(judgments, ensure_ascii=False, indent=1), encoding="utf-8")
    return judgments


def metrics(ranking: list[str], grades: dict[str, int], k: int = 5) -> dict:
    top = ranking[:k]
    got = [grades.get(key, 0) for key in top]
    gains = [{0: 0, 1: 1, 2: 3}[g] for g in got]
    ideal = sorted(({0: 0, 1: 1, 2: 3}[g] for g in grades.values()), reverse=True)[:k]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return {"p_strict": sum(g == 2 for g in got) / k, "p_lenient": sum(g >= 1 for g in got) / k,
            "ndcg": dcg / idcg if idcg else 0.0, "irrelevant": sum(g == 0 for g in got) / max(1, len(got)),
            "success": float(any(g == 2 for g in got)), "returned": len(top)}


def main() -> None:
    folder = Path(sys.argv[1])
    snapshots = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("r*.json"))]
    judgments = judge(snapshots)
    rows, per_request = {system: [] for system in SYSTEMS}, []
    for snap in snapshots:
        grades = {key: item["grade"] for key, item in judgments[snap["id"]].items()}
        line = {"id": snap["id"], "group": snap.get("group")}
        for system in SYSTEMS:
            value = metrics(snap["rankings"][system], grades)
            rows[system].append(value)
            line[system] = value
        per_request.append(line)
    human = sum(item["by"] == "human" for table in judgments.values() for item in table.values())
    total = sum(len(table) for table in judgments.values())
    lines = ["# RQ2 — chất lượng tìm nguồn (top-5)", "",
             f"{len(snapshots)} yêu cầu · {total} nguồn đã chấm · {human} chấm bởi người, "
             f"{total - human} chấm sơ bộ tự động (cần duyệt lại).", "",
             "| Hệ thống | P@5 strict | P@5 lenient | nDCG@5 | Tỉ lệ không dùng được | Success@5 |",
             "|---|---|---|---|---|---|"]
    for system in SYSTEMS:
        values = rows[system]
        mean = {key: sum(item[key] for item in values) / max(1, len(values)) for key in values[0]} if values else {}
        lines.append(f"| {system} | {mean.get('p_strict', 0):.2f} | {mean.get('p_lenient', 0):.2f} | "
                     f"{mean.get('ndcg', 0):.2f} | {mean.get('irrelevant', 0):.2f} | {mean.get('success', 0):.2f} |")
    lines += ["", "## Theo yêu cầu (P@5 strict: baseline → full)", "",
              "| Yêu cầu | Nhóm | baseline | no_probe | full | full_no_ref |", "|---|---|---|---|---|---|"]
    for line in per_request:
        lines.append(f"| {line['id']} | {line['group']} | {line['baseline']['p_strict']:.1f} | "
                     f"{line['no_probe']['p_strict']:.1f} | {line['full']['p_strict']:.1f} | "
                     f"{line['full_no_ref']['p_strict']:.1f} |")
    report = "\n".join(lines) + "\n"
    (folder / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
