"""Start Dataset Agent Phase 1 and its frontend on localhost."""
import argparse
import sys
from pathlib import Path

local_dependencies = Path(__file__).with_name(".phase1-deps")
if local_dependencies.is_dir():
    sys.path.insert(0, str(local_dependencies))

import uvicorn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    uvicorn.run("src.api.phase1:app", host="127.0.0.1", port=args.port, access_log=False)
