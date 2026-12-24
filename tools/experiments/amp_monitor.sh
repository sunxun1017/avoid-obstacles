#!/usr/bin/env bash
# Launch two MJLab viewers and TensorBoard on zjut, or reconnect after SSH drops.
set -euo pipefail
cd "$(dirname "$0")/../.."
session=amp-live-viewer
base=runs/amp-monitor
sock="$PWD/$base/tunnel.sock"
script=tools/experiments/amp_monitor.sh
mkdir -p "$base"

tunnel() {
    if ! ssh -S "$sock" -O check zjut 2>/dev/null; then
        ssh -M -S "$sock" -fNT -o ExitOnForwardFailure=yes \
            -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
            -L 127.0.0.1:8091:127.0.0.1:8091 \
            -L 127.0.0.1:8092:127.0.0.1:8092 \
            -L 127.0.0.1:6006:127.0.0.1:26006 zjut
    fi
    for port in 8091 8092 6006; do
        curl --noproxy '*' -fsS --max-time 10 "http://127.0.0.1:$port/" >/dev/null ||
            { echo "Check $session and $base logs on zjut. Run stop before retrying." >&2; exit 1; }
    done
    echo 'Roof http://127.0.0.1:8091/   Hurdle/step http://127.0.0.1:8092/   TensorBoard http://127.0.0.1:6006/'
}

latest_run() {
    local best="" log
    for log in runs/g1-amp-*-"$1"-*/train/metrics.jsonl; do
        [[ -s "$log" ]] || continue
        if [[ -z "$best" || "$log" -nt "$best" ]]; then best=$log; fi
    done
    [[ -n "$best" ]] || { echo "No $1 metrics found" >&2; return 1; }
    dirname "$(dirname "$best")"
}

serve() {
    if tmux has-session -t "=$session" 2>/dev/null; then
        echo "Reusing $session. Stop first to change runs."
        tmux list-windows -t "$session"
        return
    fi
    local gpu=$1 roof hurdle run
    roof=$2; hurdle=$3
    if [[ -z $roof ]]; then roof=$(latest_run roof); fi
    if [[ -z $hurdle ]]; then hurdle=$(latest_run hurdle-step); fi
    for run in "$roof" "$hurdle"; do
        [[ $run =~ ^runs/[a-zA-Z0-9_./-]+$ ]] || exit 2
        [[ -f $run/train_scenes.json && -f $run/train_field_cache/manifest.json &&
           -f $run/train/metrics.jsonl ]] || { echo "Incomplete run: $run"; exit 1; }
        compgen -G "$run/train/*.pt" >/dev/null || { echo "No checkpoint: $run"; exit 1; }
    done
    if [[ $gpu == auto ]]; then
        # The field environment uses cu126 without Blackwell kernels.
        gpu=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.free,name --format=csv,noheader,nounits |
            awk -F, '$4 ~ /4090/ && $3+0>8192 {print $2+0, $1}' | sort -n | awk 'NR==1 {print $2}')
    fi
    [[ $gpu =~ ^[0-9]+$ ]] || { echo "Set AMP_GPU to an available GPU index"; exit 1; }
    local py=.venv-field/bin/python
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" "$py" - <<'PY'
import socket
import torch
torch.zeros(1, device="cuda:0").add_(1).item()
for port in (8091, 8092, 26006):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", port))
PY
    local logdir="$base/$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$logdir"
    {
        echo "GPU $gpu, $roof, $hurdle"
        echo "Local checkout $4"
        git rev-parse HEAD
        git status --short
    } | tee "$logdir/versions.log"
    local play="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu $py -u tools/experiments/play_amp_viser.py"
    tmux new-session -d -s "$session" -n board -c "$PWD" \
        "exec $py -u tools/experiments/amp_tensorboard.py $roof $hurdle --port 26006 >$logdir/board.log 2>&1"
    tmux new-window -d -t "$session" -n roof -c "$PWD" \
        "exec env $play $roof --port 8091 >$logdir/roof.log 2>&1"
    tmux new-window -d -t "$session" -n hurdle -c "$PWD" \
        "exec env $play $hurdle --port 8092 >$logdir/hurdle.log 2>&1"
    echo "Logs: $PWD/$logdir"
    for ((i=0; i<180; i++)); do
        if grep -q 'AMP viewer ready' "$logdir/roof.log" &&
           grep -q 'AMP viewer ready' "$logdir/hurdle.log" &&
           grep -q 'http://127.0.0.1:26006' "$logdir/board.log"; then
            return
        fi
        if [[ $(tmux list-windows -t "$session" 2>/dev/null | wc -l) -ne 3 ]]; then
            break
        fi
        sleep 1
    done
    tail -n 10 "$logdir"/*.log >&2
    echo "Startup failed. Check the logs above and run stop before retrying." >&2
    exit 1
}

case ${1:-start} in
    start)
        gpu=${AMP_GPU:-auto}
        [[ $gpu == auto || $gpu =~ ^[0-9]+$ ]] || exit 2
        if [[ $# == 3 ]]; then
            for run in "$2" "$3"; do
                [[ $run =~ ^runs/[a-zA-Z0-9_./-]+$ ]] || exit 2
            done
            paths="$2 $3"
        elif [[ $# -le 1 ]]; then
            paths="'' ''"
        else
            echo "Usage: $0 start [runs/roof-dir runs/hurdle-dir]" >&2; exit 2
        fi
        version=$(git rev-parse HEAD)
        if [[ -n $(git status --short) ]]; then version="$version-dirty"; fi
        ssh zjut "cd embodied-learning && bash $script _serve $gpu $paths $version"
        tunnel
        ;;
    _serve) shift; serve "$@" ;;
    connect) tunnel ;;
    status)
        ssh zjut "tmux list-windows -t =$session"
        ssh -S "$sock" -O check zjut
        ;;
    stop)
        ssh -S "$sock" -O exit zjut 2>/dev/null || true
        ssh zjut "if tmux has-session -t =$session 2>/dev/null; then tmux kill-session -t =$session; fi"
        ;;
    *) echo "Usage: $0 {start|connect|status|stop}" >&2; exit 2 ;;
esac
