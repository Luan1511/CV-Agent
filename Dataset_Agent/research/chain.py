"""Run several research commands one after another in one container; stop at the first failure.

    python -m research.chain "research.labelers --labeler all" "research.label_quality"
"""
import shlex
import subprocess
import sys
import time


def main():
    for step in sys.argv[1:]:
        started = time.monotonic()
        print(f"=== {step}", flush=True)
        code = subprocess.call([sys.executable, "-m", *shlex.split(step)])
        print(f"=== {step}: exit {code} after {(time.monotonic() - started) / 60:.1f} min", flush=True)
        if code:
            sys.exit(code)


if __name__ == "__main__":
    main()
