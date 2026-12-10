"""Experiment grid: (label condition × detector family × seed), one subprocess per training run.

RQ-B conditions: ``clean`` and every noise type at 20 % / 40 % (seed-dependent noise draw).
RQ-A conditions: ``policy:<name>`` label sets built from the cached labeler predictions.
RQ-C conditions: human-cost strategies of research.practical (``manual:k``, ``calib:k[...]``).

    python -m research.grid plan --rq B                       # list runs, done or not
    python -m research.grid run  --rq B --seeds 0             # train what is missing, resumable
    python -m research.grid run  --rq A --policies agent,vote2_all,union_all
    python -m research.grid run  --rq B --families frcnn --conditions clean --epochs frcnn=2   # smoke test

Results: ``runs/<family>/<condition>/s<seed>/metrics.json`` (+ detections.json, log.txt).
Runs are never repeated once metrics.json exists; delete the folder to redo one.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import sys
import time

from research.common import gt_train_file, load_json, paths, save_json
from research.detectors import DEFAULT_EPOCHS, FAMILIES
from research.noise import NOISE_TYPES

RQB_CONDITIONS = ["clean", *(f"{kind}{rate}" for kind in NOISE_TYPES for rate in (20, 40))]
RQA_POLICIES = ["agent", "single_gdino_base", "union_all", "vote2_all", "vote3_all"]
RQC_CONDITIONS = ["clean", "manual:100", "manual:300", *(f"policy:{name}" for name in RQA_POLICIES),
                  "calib:100", "calib:100:review200:targeted", "calib:100:review200:random"]
FULL_POOL = 2000    # small hand-labelled sets train for more epochs (up to 10x) to see similar iterations


def _family_dependent(condition: str) -> bool:
    return condition.startswith("calib:")


def labels_file(condition: str, seed: int, family: str = ""):
    name = condition.replace(":", "_")
    if condition == "clean" or condition.startswith("policy:"):
        suffix = ""
    elif _family_dependent(condition):
        suffix = f"_{family}_s{seed}"
    else:
        suffix = f"_s{seed}"
    return paths()["labels"] / "train" / f"{name}{suffix}.json"


def build_labels(condition: str, seed: int, family: str = ""):
    file = labels_file(condition, seed, family)
    if file.is_file():
        return file
    gt = load_json(gt_train_file())
    if condition.startswith("policy:"):
        from research.fusion import policy_labels

        data = policy_labels(condition.split(":", 1)[1], gt)
        if len(data["images"]) != len(gt["images"]):
            raise RuntimeError(f"{condition}: only {len(data['images'])}/{len(gt['images'])} images are labelled "
                               "by every labeler of the policy; finish research.labelers first")
    elif condition.startswith(("manual:", "calib:")):
        from research.practical import build

        data = build(condition, gt, seed, family)
    else:
        from research.noise import condition_labels

        data = condition_labels(gt, condition, seed)
    return save_json(file, data)


def run_dir(family: str, condition: str, seed: int):
    return paths()["runs"] / family / condition.replace(":", "_") / f"s{seed}"


def parse_epochs(text: str | None) -> dict[str, int]:
    epochs = dict(DEFAULT_EPOCHS)
    for part in filter(None, (text or "").split(",")):
        family, _, value = part.partition("=")
        if family not in FAMILIES:
            raise SystemExit(f"Unknown family in --epochs: {family}")
        epochs[family] = int(value)
    return epochs


def planned(args) -> list[tuple[str, str, int]]:
    if args.conditions:
        conditions = args.conditions.split(",")
    elif args.rq == "A":
        conditions = [f"policy:{name}" for name in (args.policies.split(",") if args.policies else RQA_POLICIES)]
    elif args.rq == "C":
        conditions = list(RQC_CONDITIONS)
    else:
        conditions = list(RQB_CONDITIONS)
    families = args.families.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    for family in families:
        if family not in FAMILIES:
            raise SystemExit(f"Unknown family {family}")
    return [(family, condition, seed) for seed in seeds for condition in conditions for family in families]


def one(args) -> None:
    """Train a single run (called in a fresh subprocess so GPU memory is released after it)."""
    from research.detectors import train

    out = run_dir(args.family, args.condition, args.seed)
    labels_path = build_labels(args.condition, args.seed, args.family)
    labels = load_json(labels_path)
    epochs = args.epochs
    if len(labels["images"]) < FULL_POOL:
        epochs = args.epochs * min(10, -(-FULL_POOL // max(1, len(labels["images"]))))
    history = []

    def log(**row):
        history.append(row)
        print(json.dumps(row), flush=True)

    result = train(args.family, labels, out, args.seed, epochs, log)
    save_json(out / "detections.json", result.pop("detections"))
    save_json(out / "metrics.json", {
        "family": args.family, "condition": args.condition, "seed": args.seed, "epochs": epochs,
        "labels": str(labels_path), "label_info": labels.get("info", {}),
        "train_images": len(labels["images"]), "train_boxes": len(labels["annotations"]),
        "history": history, **result,
    })
    print(f"AP {result['test']['ap']:.4f} AP50 {result['test']['ap50']:.4f} in {result['seconds']:.0f}s", flush=True)


def run(args) -> None:
    epochs = parse_epochs(args.epochs)
    lock = (paths()["runs"] / ".grid.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    handle = lock.open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another grid is running")
    todo = [item for item in planned(args) if not (run_dir(*item) / "metrics.json").is_file()]
    if args.max_runs:
        todo = todo[:args.max_runs]
    print(f"{len(todo)} runs to train", flush=True)
    failures = 0
    for number, (family, condition, seed) in enumerate(todo, 1):
        out = run_dir(family, condition, seed)
        out.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        print(f"[{number}/{len(todo)}] {family} {condition} seed {seed} ({epochs[family]} epochs)", flush=True)
        with (out / "log.txt").open("w", encoding="utf-8") as log:
            code = subprocess.call([sys.executable, "-m", "research.grid", "one", "--family", family,
                                    "--condition", condition, "--seed", str(seed), "--epochs", str(epochs[family])],
                                   stdout=log, stderr=subprocess.STDOUT)
        minutes = (time.monotonic() - started) / 60
        if code:
            failures += 1
            print(f"    FAILED (exit {code}) after {minutes:.1f} min, see {out / 'log.txt'}", flush=True)
        else:
            ap = load_json(out / "metrics.json")["test"]["ap"]
            print(f"    AP {ap:.4f} in {minutes:.1f} min", flush=True)
    print(f"Done: {len(todo) - failures} trained, {failures} failed", flush=True)


def plan(args) -> None:
    epochs = parse_epochs(args.epochs)
    for family, condition, seed in planned(args):
        file = run_dir(family, condition, seed) / "metrics.json"
        state = f"AP {load_json(file)['test']['ap']:.4f}" if file.is_file() else "todo"
        print(f"{family:7s} {condition:28s} s{seed} {epochs[family]:3d} ep  {state}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        command = sub.add_parser(name)
        command.add_argument("--rq", choices=("A", "B", "C"), default="B")
        command.add_argument("--families", default=",".join(FAMILIES))
        command.add_argument("--seeds", default="0,1,2")
        command.add_argument("--conditions", help="Explicit comma-separated conditions (overrides --rq)")
        command.add_argument("--policies", help="RQ-A policy names (research.fusion.NAMED or specs)")
        command.add_argument("--epochs", help="Override epochs, e.g. frcnn=24,yolo=60")
        command.add_argument("--max-runs", type=int)
    single = sub.add_parser("one")
    single.add_argument("--family", required=True, choices=FAMILIES)
    single.add_argument("--condition", required=True)
    single.add_argument("--seed", type=int, required=True)
    single.add_argument("--epochs", type=int, required=True)
    args = parser.parse_args()
    {"plan": plan, "run": run, "one": one}[args.command](args)


if __name__ == "__main__":
    main()
