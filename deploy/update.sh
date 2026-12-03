#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
root=$(dirname -- "$repo")
shared="$root/shared"

if [[ ! -f "$shared/app.env" ]]; then
    echo "Create $shared/app.env before deploying." >&2
    exit 1
fi

mkdir -p -- "$shared/data"
exec 9>"$shared/update.lock"
flock -n 9 || exit 0

export GIT_TERMINAL_PROMPT=0
export CV_AGENT_USER="$(id -u):$(id -g)"

if [[ $(git -C "$repo" branch --show-current) != main ]] ||
   [[ -n $(git -C "$repo" status --porcelain) ]]; then
    echo "Deploy checkout must be on main with a clean working tree: $repo" >&2
    exit 1
fi

git -C "$repo" fetch origin main
target=$(git -C "$repo" rev-parse FETCH_HEAD)
git -C "$repo" merge-base --is-ancestor HEAD "$target"
git -C "$repo" merge --ff-only "$target"

compose=(docker compose --project-name cv-agent --project-directory "$root" -f "$repo/deploy/compose.yml")
image="cv-agent:$target"
container=$("${compose[@]}" ps --all -q web)
previous=""
if [[ -n "$container" ]]; then
    previous=$(docker inspect --format '{{.Config.Image}}' "$container")
    healthy=$(docker inspect --format '{{.State.Health.Status}}' "$container")
    if [[ "$previous" == "$image" && "$healthy" == healthy ]]; then
        echo "CV-Agent is already healthy at $target."
        exit 0
    fi
fi

if ! docker image inspect "$image" >/dev/null 2>&1; then
    docker build --tag "$image" "$repo/Dataset_Agent"
fi

if CV_AGENT_IMAGE="$image" "${compose[@]}" up -d --no-build --wait --wait-timeout 75; then
    echo "CV-Agent deployed $target."
else
    "${compose[@]}" logs --tail 60 web >&2 || true
    if [[ -n "$previous" && "$previous" != "$image" ]]; then
        echo "Health check failed. Restoring $previous." >&2
        CV_AGENT_IMAGE="$previous" "${compose[@]}" up -d --no-build --wait --wait-timeout 75
    fi
    exit 1
fi
