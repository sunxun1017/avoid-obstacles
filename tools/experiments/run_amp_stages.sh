#!/usr/bin/env bash
# Launch A (stage sampling + symmetry) or B (same, plus transfer rewards).
# Run from the project root. Keep training and evaluation on the same archive.
set -euo pipefail
root=${1:?experiment directory below runs/}
arm=${2:?A or B}
mode=${3:?prepare, train or eval}
[[ $root =~ ^runs/[a-zA-Z0-9_-]+$ && $arm =~ ^[AB]$ ]]
run="$root/$arm"
bank=${G1_CONTROL_BANK:-runs/g1-amp-joint175-ground-20261225/controls/all.npz}
manifest=data/amp/g1_scene_v6/manifest.json
py=${G1_PYTHON:-.venv-field-cu128/bin/python}
archive="$PWD/$root/training.zip"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$archive:$archive/src"
mkdir -p "$run"
exec 9>"$run/$mode.lock"
flock -n 9

if [[ $mode == prepare ]]; then
    # Never replace the sources of an active job.
    exec 8>"$root/prepare.lock"
    flock 8
    head=$(git rev-parse HEAD)
    git diff --quiet HEAD -- src tools
    if [[ ! -f $archive ]]; then
        git archive --format=zip --output="$archive.partial" "$head" src tools
        mv "$archive.partial" "$archive"
        printf '%s\n' "$head" > "$root/revision"
        sha256sum "$archive" "$bank" "${bank%.npz}_audit.json" "$manifest" > "$root/assets.sha256"
    fi
    [[ $(cat "$root/revision") == "$head" ]]
    sha256sum -c "$root/assets.sha256"
    [[ ! -e $run/train && ! -e $run/eval ]]
    # An existing cache is read only as a template. Every field has its own hash.
    if [[ -n ${G1_CACHE_SOURCE:-} ]]; then
        for sub in train_field_cache dev-cache; do
            if [[ -d $G1_CACHE_SOURCE/$sub && ! -e $run/$sub ]]; then
                cp -a --reflink=auto "$G1_CACHE_SOURCE/$sub" "$run/$sub"
            fi
        done
    fi
    exit 0
fi
[[ $mode == train || $mode == eval ]]
exec >> "$run/$mode.log" 2>&1
status="$run/$mode.exit.status"
if [[ $mode == train ]]; then
    status="$run/training.exit.status"
    [[ ! -e "$run/train" ]]
fi
trap 'rc=$?; echo "$rc" > "$status"; date -Is' EXIT
date -Is
echo "$$" > "$run/$mode.launch.pid"
sha256sum -c "$root/assets.sha256"
start='import sys,runpy; sys.path.pop(0); mod=sys.argv.pop(1); runpy.run_module(mod, run_name="__main__", alter_sys=True)'
if [[ $mode == eval ]]; then
    nice -n 12 "$py" -u -c "$start" tools.experiments.evaluate_amp_groups \
        --run "$run" --output "$run/eval" --cache "$run/dev-cache" \
        --end 5000 --every 50 --workers "${G1_EVAL_WORKERS:-16}" --poll 10
    exit 0
fi
gpu=${4:?GPU index}
nvidia-smi -i "$gpu" --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ $uuid == GPU-* ]]
export CUDA_VISIBLE_DEVICES="$uuid"
args=(--mode train --specialist all --v6 --grouped --compact-obs --progress-control
      --guided-bank "$bank" --motion-manifest "$manifest" --stage-sampling
      --mirror-weight 0.05 --device cuda:0 --num-envs 4096 --seed 42
      --learning-rate 0.00005 --bc-steps 3000 --amp-style-weight 0.4
      --amp-softplus-tau 0.05 --output-dir "$run" --iterations 5000)
if [[ $arm == B ]]; then
    args+=(--refined-rewards)
fi
printf '%q ' "${args[@]}" > "$run/args.txt"
echo >> "$run/args.txt"
cat "$run/args.txt"
"$py" -u -c "$start" tools.experiments.train_amp_traversal "${args[@]}" &
child=$!
echo "$child" > "$run/trainer.pid"
wait "$child"
test -s "$run/train/model_5000.pt"
test -s "$run/train/latest.pt"
test "$(wc -l < "$run/train/metrics.jsonl")" = 5000
