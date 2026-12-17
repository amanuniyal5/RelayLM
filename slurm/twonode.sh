#!/bin/bash
# Run a two-node experiment as two SLURM jobs on different nodes (run on the login node):
#   slurm/twonode.sh e5n --trials 3     # head 3x RTX 2080 Ti, tail 1x RTX 2080 Ti
#   slurm/twonode.sh e6                 # head 2x GTX 1080 Ti, tail 2x RTX 2080 Ti
# Arguments after the experiment name go to scripts/experiments.py. TAIL_OPTS and
# HEAD_OPTS add sbatch options, e.g. TAIL_OPTS=--nodelist=gnode059 to pick a node that
# already caches the model, or HEAD_OPTS=--exclude=gnode069 to avoid a broken one.
#
# Ada's QoS allows one node per job and 4 GPUs per user, so a pipeline over two nodes
# is two jobs within those limits: the tail (relaylm/twonode.py agent) is submitted
# first; once it runs, the head is submitted with the tail's node excluded, and the two
# meet in logs/twonode/<tag>/.
set -euo pipefail
cd "$(dirname "$0")/.."
exp=$1
shift
case $exp in
  e5n) head_gpus=3; tail_gpus=1; tail_opts=(--constraint=2080ti); head_type=2080ti ;;
  e6)  head_gpus=2; tail_gpus=2; tail_opts=(--constraint=2080ti); head_type=1080ti ;;
  *) echo "usage: $0 e5n|e6 [experiment args]" >&2; exit 2 ;;
esac

tag="$exp-$(date +%Y%m%d-%H%M%S)"
export TWONODE_DIR="logs/twonode/$tag"
mkdir -p "$TWONODE_DIR" logs/slurm

tail_job=$(sbatch --parsable --gres=gpu:$tail_gpus "${tail_opts[@]}" ${TAIL_OPTS:-} \
           --export=ALL,TWONODE_DIR slurm/twonode_tail.sbatch)
echo "tail job $tail_job submitted; waiting for it to start"
for _ in $(seq 360); do
  state=$(squeue -h -j "$tail_job" -o %T || true)
  [[ $state == RUNNING ]] && break
  if [[ -z $state ]]; then echo "tail job $tail_job ended before it ran" >&2; exit 1; fi
  sleep 5
done
tail_node=$(squeue -h -j "$tail_job" -o %N)
[[ -n $tail_node ]] || { echo "tail job $tail_job did not start in 30 min" >&2; exit 1; }

if [[ $head_type == 2080ti ]]; then
  head_opts=(--constraint=2080ti --exclude="$tail_node")
else      # GTX 1080 Ti nodes carry no feature tag: exclude every tagged node
  tagged=$(sinfo -h -p u22 -N -o "%N %f" | awk '$2 != "(null)" {print $1}' | sort -u | paste -sd,)
  head_opts=(--exclude="$tagged,$tail_node")
fi
head_job=$(sbatch --parsable --gres=gpu:$head_gpus "${head_opts[@]}" ${HEAD_OPTS:-} \
           --export=ALL,TWONODE_DIR slurm/twonode_head.sbatch "$exp" "$@")
echo "tail $tail_job on $tail_node, head $head_job; logs in logs/slurm/relaylm-2n-*-{$tail_job,$head_job}.out"
