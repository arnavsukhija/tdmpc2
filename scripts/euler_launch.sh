#!/usr/bin/env bash
# Submit TD-MPC2 runs to Euler via Hydra's submitit launcher.
# Run on the login node from the activated conda env:
#   scripts/euler_launch.sh task=cartpole-swingup-sparse steps=300000 seed=1,2,3
# This blocks until every job has finished, so run it inside tmux. Ctrl-C stops only the
# launcher; submitted jobs keep running (cancel them with scancel).
#
# Time limit: 24 h per job (hydra/launcher/euler.yaml). The final model is saved only at the end,
# so a job that hits the limit saves no final.pt. This script therefore defaults to
# save_freq=50000 (latest weights in <work_dir>/models/ckpt_<step>.pt); override with save_freq=N.
# State-based cartpole took ~12 h for 300k steps.
#
# - cd's into $SCRATCH/tdmpc2-opt so parse_cfg's work_dir (<cwd>/logs/<task>/<seed>/<exp>)
#   lands on scratch (no training code change needed).
# - runs from a snapshot of the tracked files under $SCRATCH/tdmpc2-opt/code, so editing or
#   checking out the repo while a job is queued does not change what the job runs.
# - gives every job its own work_dir subfolder (run_id), so jobs with equal task/seed/exp_name,
#   within one sweep or across launches, do not overwrite each other.
# - records git SHA / dirty flag at SUBMIT time as config overrides, so wandb logs them.
#   "dirty" = tracked files modified. Untracked files are ignored and not copied.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${SCRATCH:?SCRATCH is not set (are you on Euler?)}"
: "${CONDA_PREFIX:?activate the tdmpc2 conda env before launching}"
: "${CONDA_EXE:?conda is not initialised in this shell}"

SHA="$(git -C "$REPO" rev-parse HEAD)"
if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then DIRTY=true; else DIRTY=false; fi

mkdir -p "$SCRATCH/tdmpc2-opt/code"
SNAP="$(mktemp -d "$SCRATCH/tdmpc2-opt/code/$(date +%Y%m%d-%H%M%S)-${SHA:0:7}-XXXXXX")"
# -m: give the copies a fresh mtime, so scratch cleanup does not treat them as old.
git -C "$REPO" ls-files -z | tar -C "$REPO" --null -T - -cf - | tar -C "$SNAP" -xmf -

# The job unpickles train() on the compute node via `python -m submitit...` from $SCRATCH, so the
# training package dir (common/, envs/, trainer/) must be importable there. sbatch exports the env.
export PYTHONPATH="$SNAP/tdmpc2${PYTHONPATH:+:$PYTHONPATH}"

cd "$SCRATCH/tdmpc2-opt"

STAMP="$(date +%Y%m%dT%H%M%S)"  # the T keeps parse_cfg's arithmetic shortcut from reading it as a sum
EXTRA=()
case " $* " in *" save_freq="*) ;; *) EXTRA+=("save_freq=50000") ;; esac

exec python "$SNAP/tdmpc2/train.py" -m hydra/launcher=euler \
  "hydra.sweep.dir=$SCRATCH/tdmpc2-opt/sweeps/\${now:%Y-%m-%d}/\${now:%H-%M-%S}" \
  "git_sha='$SHA'" "git_dirty='$DIRTY'" "run_id='$STAMP-\${hydra:job.num}'" \
  ${EXTRA[@]+"${EXTRA[@]}"} "$@"
