#!/usr/bin/env bash
# Launch A (stage sampling + weak mirror), B (A + refined rewards),
# C (Stage 1: true PPO/AMP symmetry + softened narrow hurdle window), or
# D (Stage 2: warm-started generalized geometry + speed/dynamics/field DR).
# Run from the project root. Keep training and evaluation on the same archive.
set -euo pipefail
root=${1:?experiment directory below runs/}
arm=${2:?A, B, C or D}
mode=${3:?prepare, train or eval}
[[ $root =~ ^runs/[a-zA-Z0-9_-]+$ && $arm =~ ^[ABCD]$ ]]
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
        cache_subs=(train_field_cache dev-cache)
        if [[ $arm == D && ${G1_RANDOM_SCENES:-64} -gt 0 ]]; then
            cache_subs=(dev-cache)
        fi
        for sub in "${cache_subs[@]}"; do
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
final_iters=5000
if [[ $arm == D ]]; then
    final_iters=${G1_STAGE2_ITERS:-3000}
fi
if [[ $mode == eval ]]; then
    nice -n 12 "$py" -u -c "$start" tools.experiments.evaluate_amp_groups \
        --run "$run" --output "$run/eval" --cache "$run/dev-cache" \
        --end "$final_iters" --every 50 --workers "${G1_EVAL_WORKERS:-16}" --poll 10
    exit 0
fi
gpu=${4:?GPU index}
nvidia-smi -i "$gpu" --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ $uuid == GPU-* ]]
export CUDA_VISIBLE_DEVICES="$uuid"
args=(--mode train --specialist all --v6 --grouped --compact-obs --progress-control
      --guided-bank "$bank" --motion-manifest "$manifest" --stage-sampling
      --device cuda:0 --num-envs 4096 --seed 42
      --learning-rate 0.00005 --amp-style-weight 0.4
      --amp-softplus-tau 0.05 --output-dir "$run")
if [[ $arm == C ]]; then
    args+=(--bc-steps 3000 --iterations 5000
           --mirror-augment --mirror-weight 0.20 --narrow-hurdle
           --entropy-coef 0.001 --amp-input-noise 0.05
           --amp-disc-target-loss 0.12 --amp-replay-size 1048576)
elif [[ $arm == D ]]; then
    init_ckpt=${G1_INIT_FROM:?Set G1_INIT_FROM to a Stage 1 checkpoint for arm D}
    args+=(--init-from "$init_ckpt" --init-critic --iterations "${G1_STAGE2_ITERS:-3000}"
           --mirror-augment --mirror-weight 0.20 --narrow-hurdle
           --entropy-coef 0.001 --amp-input-noise 0.05
           --amp-disc-target-loss 0.12 --amp-replay-size 1048576
           --random-scenes "${G1_RANDOM_SCENES:-64}"
           --dr-profile "${G1_DR_PROFILE:-deploy}"
           --dr-ramp-iters "${G1_DR_RAMP_ITERS:-500}")
    if [[ ${G1_ANTI_DRAG:-0} == 1 ]]; then
        args+=(--anti-drag)
    fi
else
    args+=(--bc-steps 3000 --iterations 5000 --mirror-weight 0.05)
    if [[ $arm == B ]]; then
        args+=(--refined-rewards)
    fi
fi
printf '%q ' "${args[@]}" > "$run/args.txt"
echo >> "$run/args.txt"
cat "$run/args.txt"
"$py" -u -c "$start" tools.experiments.train_amp_traversal "${args[@]}" &
child=$!
echo "$child" > "$run/trainer.pid"
wait "$child"
test -s "$run/train/model_${final_iters}.pt"
test -s "$run/train/latest.pt"
test "$(wc -l < "$run/train/metrics.jsonl")" = "$final_iters"
