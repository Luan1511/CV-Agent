"""Aggregate finished runs into the RQ-A / RQ-B answers (tables, tests, plots).

RQ-B
* relative drop  d = AP(condition) / AP(clean, same family and seed) − 1
* sensitivity    slope of d against the noise rate (least squares through the origin, per seed)
* interaction    two-way ANOVA  d ~ type × family (+ rate); partial η² per term
* ranking        Kendall τ between families' orderings of the four noise types
RQ-A
* predicted drop of a policy for a family = Σ_type sensitivity[family, type] × profile[policy, type]
  (profile from label_quality.py); compared with the measured drop (MAE, Spearman ρ)

    python -m research.analyze        # writes reports/analysis.md, analysis.json and *.png
"""
from __future__ import annotations

import itertools
import json

from research.common import load_json, paths, save_json
from research.noise import NOISE_TYPES

METRICS = ("ap", "ap50", "ap75", "ap_small", "ap_medium", "ap_large")


def load_runs():
    import pandas as pd

    rows = []
    for file in sorted(paths()["runs"].glob("*/*/s*/metrics.json")):
        data = load_json(file)
        rows.append({"family": data["family"], "condition": data["condition"], "seed": data["seed"],
                     "epochs": data["epochs"], "seconds": data["seconds"],
                     **{m: data["test"][m] for m in METRICS}})
    return pd.DataFrame(rows)


def split_condition(condition: str):
    for kind in NOISE_TYPES:
        if condition.startswith(kind) and condition[len(kind):].isdigit():
            return kind, int(condition[len(kind):]) / 100
    return None, None


def with_drops(runs, metric="ap"):
    clean = runs[runs.condition == "clean"].set_index(["family", "seed"])[metric]
    runs = runs.copy()
    runs["clean"] = [clean.get((f, s)) for f, s in zip(runs.family, runs.seed)]
    runs["drop"] = runs[metric] / runs["clean"] - 1
    runs[["type", "rate"]] = [split_condition(c) for c in runs.condition]
    return runs


def sensitivities(drops):
    """slope[family][type]: mean ± std over seeds of the drop per unit noise rate."""
    import numpy as np

    noisy = drops[drops.type.notna()]
    out = {}
    for (family, kind), group in noisy.groupby(["family", "type"]):
        slopes = []
        for _, seed_rows in group.groupby("seed"):
            rate, drop = seed_rows.rate.to_numpy(float), seed_rows["drop"].to_numpy(float)
            if np.isfinite(drop).all() and (rate ** 2).sum():
                slopes.append(float((rate * drop).sum() / (rate ** 2).sum()))
        if slopes:
            out.setdefault(family, {})[kind] = {"mean": float(np.mean(slopes)), "std": float(np.std(slopes, ddof=1)) if len(slopes) > 1 else None,
                                                "seeds": len(slopes)}
    return out


def anova(drops):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    noisy = drops[drops.type.notna() & drops["drop"].notna()]
    if noisy.family.nunique() < 2 or noisy.type.nunique() < 2 or len(noisy) < 12:
        return None
    model = smf.ols("drop ~ C(type) * C(family) + C(rate)", data=noisy).fit()
    table = sm.stats.anova_lm(model, typ=2)
    residual = float(table.loc["Residual", "sum_sq"])
    return {term: {"F": None if term == "Residual" else float(row["F"]),
                   "p": None if term == "Residual" else float(row["PR(>F)"]),
                   "partial_eta2": None if term == "Residual" else float(row["sum_sq"] / (row["sum_sq"] + residual))}
            for term, row in table.iterrows()}


def ranking(slopes):
    from scipy.stats import kendalltau

    families = [f for f in slopes if len(slopes[f]) == len(NOISE_TYPES)]
    orders = {f: sorted(NOISE_TYPES, key=lambda k: slopes[f][k]["mean"]) for f in families}   # most harmful first
    taus = {}
    for a, b in itertools.combinations(families, 2):
        tau = kendalltau([slopes[a][k]["mean"] for k in NOISE_TYPES], [slopes[b][k]["mean"] for k in NOISE_TYPES])
        taus[f"{a}~{b}"] = {"tau": float(tau.statistic), "p": float(tau.pvalue)}
    return {"most_harmful_first": orders, "kendall": taus}


def rqa(runs, slopes, quality):
    import numpy as np
    from scipy.stats import spearmanr

    if not quality:
        return None
    drops = with_drops(runs)
    policies = drops[drops.condition.str.startswith("policy:")]
    rows = []
    for (family, condition), group in policies.groupby(["family", "condition"]):
        name = condition.split(":", 1)[1]
        profile = quality.get("policies", {}).get(name, {}).get("profile")
        predicted = None
        if profile and family in slopes and all(k in slopes[family] for k in NOISE_TYPES):
            predicted = sum(slopes[family][k]["mean"] * profile[k] for k in NOISE_TYPES)
        rows.append({"family": family, "policy": name, "ap": float(group.ap.mean()), "ap_std": float(group.ap.std(ddof=1)) if len(group) > 1 else None,
                     "ap_small": float(group.ap_small.mean()), "drop": float(group["drop"].mean()),
                     "predicted_drop": predicted, "profile": profile, "seeds": int(len(group))})
    fit = {}
    for family in {r["family"] for r in rows}:
        pairs = [(r["predicted_drop"], r["drop"]) for r in rows if r["family"] == family and r["predicted_drop"] is not None]
        if len(pairs) >= 3:
            p, a = np.array(pairs).T
            fit[family] = {"mae": float(np.abs(p - a).mean()), "spearman": float(spearmanr(p, a).statistic), "n": len(pairs)}
    best = {}
    for family in {r["family"] for r in rows}:
        mine = [r for r in rows if r["family"] == family]
        best[family] = max(mine, key=lambda r: r["ap"])["policy"]
    return {"rows": rows, "prediction": fit, "best_policy": best}


def plots(drops, slopes, rqa_result, quality, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    families = sorted(drops.family.unique())
    if len(families):
        fig, axes = plt.subplots(1, len(families), figsize=(5 * len(families), 4), sharey=True, squeeze=False)
        for ax, family in zip(axes[0], families):
            mine = drops[drops.family == family]
            clean = mine[mine.condition == "clean"].ap
            for kind in NOISE_TYPES:
                points = [(0.0, clean.mean(), clean.std(ddof=1) if len(clean) > 1 else 0)]
                for rate, group in mine[mine.type == kind].groupby("rate"):
                    points.append((rate, group.ap.mean(), group.ap.std(ddof=1) if len(group) > 1 else 0))
                if len(points) > 1:
                    x, y, e = zip(*sorted(points))
                    ax.errorbar([v * 100 for v in x], y, yerr=e, marker="o", capsize=3, label=kind)
            ax.set_title(family)
            ax.set_xlabel("noise rate (% of GT boxes)")
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel("test AP (COCO)")
        axes[0][-1].legend()
        fig.tight_layout()
        fig.savefig(out / "rqb_noise_curves.png", dpi=150)
        plt.close(fig)
    if rqa_result and any(r["predicted_drop"] is not None for r in rqa_result["rows"]):
        fig, ax = plt.subplots(figsize=(5, 5))
        for family in families:
            pts = [(r["predicted_drop"], r["drop"], r["policy"]) for r in rqa_result["rows"]
                   if r["family"] == family and r["predicted_drop"] is not None]
            if pts:
                ax.scatter([p[0] for p in pts], [p[1] for p in pts], label=family)
                for x, y, name in pts:
                    ax.annotate(name, (x, y), fontsize=7)
        lims = ax.get_xlim() + ax.get_ylim()
        ax.plot([min(lims), max(lims)], [min(lims), max(lims)], "k--", lw=0.8)
        ax.set_xlabel("predicted relative AP drop")
        ax.set_ylabel("measured relative AP drop")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "rqa_predicted_vs_measured.png", dpi=150)
        plt.close(fig)
    subsets = (quality or {}).get("subsets")
    if subsets:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        rows = [r for r in subsets if r["mean_miss_lift"] is not None]
        scatter = ax.scatter([r["mean_miss_lift"] for r in rows], [r["gain_f1"] for r in rows],
                             c=[r["size"] for r in rows], cmap="viridis", s=18)
        fig.colorbar(scatter, label="labelers in the subset")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("mean pairwise miss lift (1 = independent errors)")
        ax.set_ylabel("F1 gain over best member")
        fig.tight_layout()
        fig.savefig(out / "rqa_subset_gain.png", dpi=150)
        plt.close(fig)


def markdown(runs, slopes, anova_table, rank, rqa_result, quality):
    lines = ["# Kết quả thí nghiệm RQ-A / RQ-B", "", f"Số lượt huấn luyện xong: {len(runs)}", ""]
    if len(runs):
        lines += ["## AP trên tập test (mean ± std theo seed)", "", "| family | condition | seeds | AP | AP50 | AP75 | AP_small |",
                  "|---|---|---|---|---|---|---|"]
        for (family, condition), group in runs.groupby(["family", "condition"]):
            def cell(metric):
                std = group[metric].std(ddof=1) if len(group) > 1 else 0
                return f"{group[metric].mean() * 100:.1f} ± {std * 100:.1f}"
            lines.append(f"| {family} | {condition} | {len(group)} | {cell('ap')} | {cell('ap50')} | {cell('ap75')} | {cell('ap_small')} |")
        lines.append("")
    if slopes:
        lines += ["## RQ-B: độ nhạy (AP giảm tương đối trên mỗi 100% nhiễu)", "", "| family | " + " | ".join(NOISE_TYPES) + " |",
                  "|---|" + "---|" * len(NOISE_TYPES)]
        for family, values in slopes.items():
            cells = [f"{values[k]['mean']:.3f}" + (f" ± {values[k]['std']:.3f}" if values.get(k, {}).get("std") else "")
                     if k in values else "–" for k in NOISE_TYPES]
            lines.append(f"| {family} | " + " | ".join(cells) + " |")
        lines.append("")
    if anova_table:
        lines += ["### ANOVA hai chiều trên độ giảm tương đối", "", "| term | F | p | partial η² |", "|---|---|---|---|"]
        for term, row in anova_table.items():
            if term != "Residual":
                lines.append(f"| {term} | {row['F']:.2f} | {row['p']:.4f} | {row['partial_eta2']:.3f} |")
        lines.append("")
    if rank and rank["most_harmful_first"]:
        lines += ["### Thứ tự loại lỗi hại nhất", ""]
        lines += [f"- {family}: {' > '.join(order)}" for family, order in rank["most_harmful_first"].items()]
        lines += [f"- Kendall τ {pair}: {v['tau']:.2f} (p = {v['p']:.3f})" for pair, v in rank["kendall"].items()]
        lines.append("")
    if quality and quality.get("policies"):
        lines += ["## RQ-A: chất lượng nhãn theo chính sách (so với GT COCO)", "",
                  "| policy | P | R | F1 | missing | spurious | localization | class | recall small | area KS |", "|---|---|---|---|---|---|---|---|---|---|"]
        for name, q in quality["policies"].items():
            p = q["profile"]
            ks = q["area_ks"]["statistic"] if q.get("area_ks") else "–"
            lines.append(f"| {name} | {q['precision']:.3f} | {q['recall']:.3f} | {q['f1']:.3f} | {p['missing']:.3f} | "
                         f"{p['spurious']:.3f} | {p['localization']:.3f} | {p['class']:.3f} | {q['recall_by']['size']['small']} | {ks} |")
        lines.append("")
    if rqa_result and rqa_result["rows"]:
        lines += ["## RQ-A: huấn luyện trên nhãn của từng chính sách", "", "| family | policy | AP | AP_small | drop đo được | drop dự đoán |",
                  "|---|---|---|---|---|---|"]
        for r in sorted(rqa_result["rows"], key=lambda r: (r["family"], -r["ap"])):
            pred = f"{r['predicted_drop']:.3f}" if r["predicted_drop"] is not None else "–"
            lines.append(f"| {r['family']} | {r['policy']} | {r['ap'] * 100:.1f} | {r['ap_small'] * 100:.1f} | {r['drop']:.3f} | {pred} |")
        lines += [""] + [f"- Chính sách tốt nhất cho {f}: **{p}**" for f, p in rqa_result["best_policy"].items()]
        lines += [f"- Dự đoán từ độ nhạy RQ-B ({f}): MAE {v['mae']:.3f}, Spearman ρ {v['spearman']:.2f} (n={v['n']})"
                  for f, v in rqa_result["prediction"].items()]
        lines.append("")
    return "\n".join(lines)


def main():
    out = paths()["reports"]
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    quality_file = out / "rqa_label_quality.json"
    quality = load_json(quality_file) if quality_file.is_file() else None
    if runs.empty:
        drops, slopes, anova_table, rank, rqa_result = runs, {}, None, None, None
    else:
        drops = with_drops(runs)
        slopes = sensitivities(drops)
        anova_table = anova(drops)
        rank = ranking(slopes)
        rqa_result = rqa(runs, slopes, quality)
        plots(drops, slopes, rqa_result, quality, out)
    report = markdown(runs, slopes, anova_table, rank, rqa_result, quality)
    (out / "analysis.md").write_text(report, encoding="utf-8")
    save_json(out / "analysis.json", json.loads(json.dumps(
        {"sensitivity": slopes, "anova": anova_table, "ranking": rank, "rqa": rqa_result}, default=float)))
    print(report)


if __name__ == "__main__":
    main()
