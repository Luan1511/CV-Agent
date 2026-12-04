#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
root=$(dirname -- "$repo")
shared="$root/shared"
mode_file="$shared/torch-target"

if [[ ! -f "$shared/app.env" ]]; then
    echo "Create $shared/app.env before deploying." >&2
    exit 1
fi

mkdir -p -- "$shared/data"
exec 9>"$shared/update.lock"
if [[ $# -gt 0 ]]; then
    flock 9
else
    flock -n 9 || exit 0
fi

select_cuda_target() {
    local status
    status=$(LC_ALL=C nvidia-smi) || return 1
    if [[ $status =~ CUDA[[:space:]]Version:[[:space:]]+([0-9]+)\.([0-9]+) ]]; then
        local major=${BASH_REMATCH[1]} minor=${BASH_REMATCH[2]}
        if (( major > 12 || (major == 12 && minor >= 8) )); then
            echo cu128
        elif (( major == 12 && minor >= 6 )); then
            echo cu126
        elif (( major >= 12 || (major == 11 && minor >= 8) )); then
            echo cu118
        else
            return 1
        fi
    else
        return 1
    fi
}

previous_mode=cpu
if [[ -f "$mode_file" ]]; then
    read -r previous_mode < "$mode_file"
fi
torch_target=$previous_mode
case "${1:-}" in
    "") ;;
    --gpu)
        torch_target=$(select_cuda_target) || {
            echo "GPU setup requires nvidia-smi and an NVIDIA driver reporting CUDA 11.8 or later." >&2
            exit 1
        }
        ;;
    --cpu) torch_target=cpu ;;
    *) echo "Usage: $0 [--gpu|--cpu]" >&2; exit 2 ;;
esac
case "$torch_target" in
    cpu|cu118|cu126|cu128) ;;
    *) echo "Invalid PyTorch target in $mode_file: $torch_target" >&2; exit 2 ;;
esac

export GIT_TERMINAL_PROMPT=0
export CV_AGENT_USER="$(id -u):$(id -g)"

if [[ $(git -C "$repo" branch --show-current) != main ]] ||
   [[ -n $(git -C "$repo" status --porcelain) ]]; then
    echo "Deploy checkout must be on main with a clean working tree: $repo" >&2
    exit 1
fi

git -C "$repo" fetch origin main
remote=$(git -C "$repo" rev-parse FETCH_HEAD)
if ! git -C "$repo" merge-base --is-ancestor "$remote" HEAD; then
    git -C "$repo" merge --ff-only "$remote"
fi
target=$(git -C "$repo" rev-parse HEAD)

base_compose=(docker compose --project-name cv-agent --project-directory "$root" -f "$repo/deploy/compose.yml")
if [[ -f "$shared/deploy.env" ]]; then
    base_compose+=(--env-file "$shared/deploy.env")
fi
compose=("${base_compose[@]}")
image="cv-agent:$target"
if [[ $torch_target != cpu ]]; then
    compose+=(-f "$repo/deploy/compose.gpu.yml")
    image+="-$torch_target"
fi

container=$("${base_compose[@]}" ps --all -q web)
previous=""
if [[ -n "$container" ]]; then
    previous=$(docker inspect --format '{{.Config.Image}}' "$container")
fi

if ! docker image inspect "$image" >/dev/null 2>&1; then
    docker build --build-arg "TORCH_TARGET=$torch_target" --tag "$image" "$repo/Dataset_Agent"
fi

if [[ $torch_target != cpu && $previous != "$image" ]]; then
    if ! docker run --rm --gpus 1 --user "$CV_AGENT_USER" "$image" python -c \
        'import torch; print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda").item())'; then
        echo "CUDA check failed before switching containers. Check NVIDIA Container Toolkit and the host driver." >&2
        exit 1
    fi
fi

if CV_AGENT_IMAGE="$image" "${compose[@]}" up -d --no-build --wait --wait-timeout 75; then
    if [[ $torch_target != "$previous_mode" ]]; then
        printf '%s\n' "$torch_target" > "$mode_file.tmp"
        mv -f -- "$mode_file.tmp" "$mode_file"
    fi
    echo "CV-Agent deployed $target ($torch_target)."
else
    "${compose[@]}" logs --tail 60 web >&2 || true
    if [[ -n "$previous" && "$previous" != "$image" ]]; then
        rollback=("${base_compose[@]}")
        case "$previous" in
            *-cu118|*-cu126|*-cu128) rollback+=(-f "$repo/deploy/compose.gpu.yml") ;;
        esac
        echo "Health check failed. Restoring $previous." >&2
        CV_AGENT_IMAGE="$previous" "${rollback[@]}" up -d --no-build --wait --wait-timeout 75
    fi
    exit 1
fi
