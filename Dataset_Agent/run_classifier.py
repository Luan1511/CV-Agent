"""
NVIDIA NIM Vision Image Classifier — CLI
=====================================
Dung NVIDIA NIM de phan loai anh sau khi crawl:
  CORRECT   -> data/validated/nim__<class>/
  INCORRECT -> data/rejected/nim__<class>/

Usage:
  # Auto-detect directory tu class name
  python run_classifier.py -c "black soldier larvae"
  python run_classifier.py -c "cat" -c "dog"

  # Chi dinh thu muc cu the
  python run_classifier.py -c "cat" --dir "data/raw/webcrawl__cat"

  # Preview only (still calls API; does not copy files)
  python run_classifier.py -c "cat" --dry-run

  # Dung model khac (default: nvidia/nemotron-3-nano-omni-30b-a3b-reasoning)
  python run_classifier.py -c "cat" --model nvidia/nemotron-3-nano-omni-30b-a3b-reasoning

  # Dieu chinh rate limit theo tai khoan NVIDIA
  python run_classifier.py -c "cat" --rpm 5

API Key: dat NVIDIA_API_KEY trong .env
Lay key mien phi: https://build.nvidia.com/
"""
import argparse
import asyncio
import os
import sys
from pathlib import Path

# UTF-8 output for Windows terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def _find_dir(class_name: str) -> Path | None:
    """Tim thu muc crawl tu class name."""
    safe = class_name.replace(" ", "_").replace("/", "__")
    candidates = [
        Path(f"data/raw/webcrawl__{safe}"),
        Path(f"data/raw/{safe}"),
        Path(f"data/raw/huggingface__{safe}"),
    ]
    for p in candidates:
        if p.exists() and any(p.iterdir()):
            return p
    return None


async def classify_class(
    class_name: str,
    source_dir: Path,
    model_name: str,
    rpm: int,
    grid_size: int,
    dry_run: bool,
):
    from src.tools.nim_validator import NIMImageClassifier

    batch = grid_size * grid_size
    savings = round((1 - 1 / batch) * 100)
    mode_label = f"Grid {grid_size}x{grid_size} ({batch} imgs/call, ~{savings}% fewer requests)"
    if grid_size == 1:
        mode_label = "Single (1 img/call, no grid)"

    print(f"\n  Classifying: [{class_name}]")
    print(f"  Source dir : {source_dir}")
    print(f"  Model      : {model_name}")
    print(f"  Rate limit : {rpm} RPM (1 API call every {60/rpm:.1f}s)")
    print(f"  Grid mode  : {mode_label}")
    print(f"  Mode       : {'DRY-RUN (no output copies)' if dry_run else 'LIVE (originals preserved)'}")
    print()

    classifier = NIMImageClassifier(
        model_name=model_name,
        rpm=rpm,
        grid_size=grid_size,
    )

    stats = await classifier.classify_directory(
        source_dir=source_dir,
        class_name=class_name,
        move_files=not dry_run,
    )
    return stats


async def main(
    classes: list[str],
    dirs: list[str],
    model_name: str,
    rpm: int,
    grid_size: int,
    dry_run: bool,
):
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")

    print("\n" + "=" * 64)
    print("  NVIDIA NIM IMAGE CLASSIFIER")
    print("=" * 64)
    model_name = model_name or os.getenv("NVIDIA_CLASSIFY_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning")
    print(f"  Classes : {classes}")
    print(f"  Model   : {model_name}")
    print(f"  Mode    : {'DRY-RUN' if dry_run else 'LIVE'}")
    print("=" * 64)

    all_stats = []
    for i, class_name in enumerate(classes):
        # Resolve source directory
        if i < len(dirs) and dirs[i]:
            source_dir = Path(dirs[i])
        else:
            source_dir = _find_dir(class_name)
            if not source_dir:
                print(f"\n  [ERROR] Cannot find directory for class '{class_name}'")
                print(f"  Hint: Run crawler first:")
                print(f"    python run_crawler.py -c \"{class_name}\" -n 200")
                continue

        try:
            stats = await classify_class(
                class_name=class_name,
                source_dir=source_dir,
                model_name=model_name,
                rpm=rpm,
                grid_size=grid_size,
                dry_run=dry_run,
            )
            all_stats.append(stats)
        except ValueError as e:
            print(f"\n  [ERROR] {e}")
            sys.exit(1)
        except Exception as e:
            print(f"\n  [ERROR] Failed to classify '{class_name}': {e}")

    # Summary
    if not all_stats:
        return

    print("\n" + "=" * 64)
    print("  CLASSIFICATION SUMMARY")
    print("=" * 64)
    grand_total = grand_correct = grand_incorrect = grand_errors = 0

    for s in all_stats:
        pct = f"{s.accuracy:.1f}%"
        print(f"\n  [{s.class_name}]")
        print(f"    Total images : {s.total}")
        print(f"    RELEVANT     : {s.correct}  ->  {s.correct_dir}")
        print(f"    IRRELEVANT   : {s.incorrect}  ->  {s.incorrect_dir}")
        print(f"    Errors       : {s.errors}")
        print(f"    Keep rate    : {pct}")
        grand_total += s.total
        grand_correct += s.correct
        grand_incorrect += s.incorrect
        grand_errors += s.errors

    grand_acc = grand_correct / max(grand_total - grand_errors, 1) * 100
    print(f"\n  GRAND TOTAL  : {grand_total} images processed")
    print(f"  KEPT         : {grand_correct} images (relevant)")
    print(f"  REJECTED     : {grand_incorrect} images (irrelevant)")
    print(f"  ERRORS       : {grand_errors} images")
    print(f"  KEEP RATE    : {grand_acc:.1f}%")
    print("=" * 64 + "\n")

    if not dry_run:
        print("  Images copied to:")
        for s in all_stats:
            print(f"    Relevant   : {s.correct_dir}")
            print(f"    Irrelevant : {s.incorrect_dir}")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NVIDIA NIM Vision Image Classifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example:\n  python run_classifier.py -c \"black soldier larvae\"\n  python run_classifier.py -c \"cat\" -c \"dog\" --dry-run"
    )
    parser.add_argument("-c", "--class-name", dest="classes", action="append",
                        default=[], metavar="CLASS", help="Class name (repeat for multiple)")
    parser.add_argument("--dir", dest="dirs", action="append",
                        default=[], metavar="DIR", help="Source directory (match order of -c)")
    parser.add_argument("--model", default="",
                        help="NVIDIA NIM model name (default: nvidia/nemotron-3-nano-omni-30b-a3b-reasoning from .env)")
    parser.add_argument("--rpm", type=int, default=5,
                        help="Requests per minute (default: 5; adjust to your endpoint limit)")
    parser.add_argument("--grid-size", type=int, default=2, choices=[1, 2, 3, 4],
                        help="Grid size: 1=single, 2=2x2 (75%% saved), 3=3x3 (88%% saved) [default: 2]")
    parser.add_argument("--dry-run", action="store_true",
                        help="Call API and preview decisions without copying files")
    args = parser.parse_args()
    if args.rpm <= 0:
        parser.error("--rpm must be positive")

    if not args.classes:
        parser.print_help()
        print("\nExample: python run_classifier.py -c \"black soldier larvae\"")
        sys.exit(0)

    model = args.model  # Resolve .env inside main(), before classifier initialization.
    asyncio.run(main(args.classes, args.dirs, model, args.rpm, args.grid_size, args.dry_run))
