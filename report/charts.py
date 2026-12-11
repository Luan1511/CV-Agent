"""Draw report figures from the research results (run inside cv-agent-research:dev)."""
import csv, glob, json, os, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W, OUT = "/work", "/out"
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": 0.3})
FAM = {"yolo": "YOLOv8s", "frcnn": "Faster R-CNN", "rtdetr": "RT-DETR"}
TYPES = {"missing": "Sót khung", "spurious": "Thừa khung", "localization": "Khung lệch", "class": "Sai lớp"}

def ap(root, fam, cond):
    vals = [json.load(open(f))["test"]["ap"] * 100 for f in glob.glob(f"{root}/runs/{fam}/{cond}/s*/metrics.json")]
    return (st.mean(vals), st.pstdev(vals)) if vals else (None, None)

# 1. Training loss, clean seed 0
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, fam in zip(axes, FAM):
    run = f"{W}/runs/{fam}/clean/s0"
    if fam == "yolo":
        rows = list(csv.DictReader(open(glob.glob(f"{run}/yolo/**/results.csv", recursive=True)[0])))
        rows = [{k.strip(): v for k, v in r.items()} for r in rows]
        x = [int(r["epoch"]) for r in rows]
        for key, name in (("train/box_loss", "box"), ("train/cls_loss", "cls"), ("train/dfl_loss", "dfl")):
            ax.plot(x, [float(r[key]) for r in rows], label=name)
        ax.legend()
    else:
        h = [r for r in json.load(open(f"{run}/metrics.json"))["history"] if r.get("loss") is not None]
        ax.plot([r["epoch"] for r in h], [r["loss"] for r in h], label="tổng loss")
        if fam == "rtdetr":
            ax.set_yscale("log")
    ax.set_title(f"{FAM[fam]} (nhãn sạch, seed 0)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss huấn luyện")
fig.tight_layout(); fig.savefig(f"{OUT}/h1_train_loss.png", dpi=200); plt.close(fig)

# 2. AP vs noise rate
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
for ax, fam in zip(axes, FAM):
    c = ap(W, fam, "clean")[0]
    for t, name in TYPES.items():
        ys = [c] + [ap(W, fam, f"{t}{r}")[0] for r in (20, 40)]
        ax.plot([0, 20, 40], ys, marker="o", label=name)
    ax.set_title(FAM[fam]); ax.set_xlabel("Tỉ lệ nhiễu (%)"); ax.set_ylabel("AP (%)"); ax.set_xticks([0, 20, 40])
axes[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/h2_noise_curves.png", dpi=200); plt.close(fig)

# 3. Sensitivity bars
sens = json.load(open(f"{W}/reports/analysis.json"))["sensitivity"]
fig, ax = plt.subplots(figsize=(8, 3.6))
width = 0.25
for i, fam in enumerate(FAM):
    xs = [j + (i - 1) * width for j in range(4)]
    ax.bar(xs, [-sens[fam][t]["mean"] for t in TYPES], width, label=FAM[fam])
ax.set_xticks(range(4)); ax.set_xticklabels(TYPES.values())
ax.set_ylabel("Mức giảm AP tương đối\ntrên mỗi đơn vị nhiễu"); ax.legend()
fig.tight_layout(); fig.savefig(f"{OUT}/h3_sensitivity.png", dpi=200); plt.close(fig)

# 4. Label quality (COCO)
q = json.load(open(f"{W}/reports/rqa_label_quality.json"))["policies"]
names = ["agent", "vote2_all", "vote3_all", "union_all", "single_gdino_base", "single_owlv2", "single_florence2"]
fig, ax = plt.subplots(figsize=(9, 3.6))
for i, (k, lab) in enumerate((("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))):
    ax.bar([j + (i - 1) * 0.27 for j in range(len(names))], [q[n][k] for n in names], 0.27, label=lab)
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=20, fontsize=8)
ax.set_ylim(0, 1); ax.legend(); ax.set_ylabel("Giá trị")
fig.tight_layout(); fig.savefig(f"{OUT}/h4_label_quality.png", dpi=200); plt.close(fig)

# 5. AP per policy and family (COCO)
pols = ["clean", "policy_agent", "policy_single_gdino_base", "policy_vote2_all", "policy_vote3_all", "policy_union_all"]
labels = ["clean", "agent", "gdino_base", "vote2_all", "vote3_all", "union_all"]
fig, ax = plt.subplots(figsize=(9, 3.6))
for i, fam in enumerate(FAM):
    vals = [ap(W, fam, p) for p in pols]
    ax.bar([j + (i - 1) * 0.27 for j in range(len(pols))], [v[0] for v in vals], 0.27,
           yerr=[v[1] for v in vals], capsize=2, label=FAM[fam])
ax.set_xticks(range(len(pols))); ax.set_xticklabels(labels); ax.set_ylabel("AP (%)"); ax.legend()
fig.tight_layout(); fig.savefig(f"{OUT}/h5_policy_ap.png", dpi=200); plt.close(fig)

# 6. RQ-C: AP vs human images
V = f"{W}/visdrone"
pts = [("manual:100", 100), ("manual:300", 300), ("clean", 2000)]
calib = [("policy:agent", 0), ("policy:vote2_all", 0), ("calib:100", 100), ("calib:100:review200:targeted", 300)]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, fam in zip(axes, ("yolo", "frcnn")):
    for group, lab, mk in ((pts, "Gán tay rồi huấn luyện", "o-"), (calib, "Agent tự gán + người hiệu chỉnh", "s--")):
        xs, ys = [], []
        for cond, cost in group:
            m = ap(V, fam, cond.replace(":", "_"))[0]
            if m is not None:
                xs.append(cost); ys.append(m)
        ax.plot(xs, ys, mk, label=lab)
    r = ap(V, fam, "calib_100_review200_random")[0]
    ax.plot([300], [r], "^", label="Hiệu chỉnh 200 ảnh ngẫu nhiên")
    ax.set_xscale("symlog", linthresh=100); ax.set_xticks([0, 100, 300, 2000]); ax.set_xticklabels(["0", "100", "300", "2000"])
    ax.set_title(f"{FAM[fam]} trên VisDrone"); ax.set_xlabel("Số ảnh người phải gán/sửa"); ax.set_ylabel("AP (%)")
axes[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/h6_rqc_cost.png", dpi=200); plt.close(fig)
print("ok")
