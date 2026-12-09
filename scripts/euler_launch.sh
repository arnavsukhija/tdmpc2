#!/usr/bin/env bash
# Submit TD-MPC2 runs to Euler via Hydra's submitit launcher.
# Run on the login node from the activated conda env:
#   scripts/euler_launch.sh task=dog-run seed=1,2,3 wandb_entity=<entity>
#
# - cd's into $SCRATCH/tdmpc2-opt so parse_cfg's work_dir (<cwd>/logs/<task>/<seed>/<exp>)
#   lands on scratch (no training code change needed).
# - records git SHA / dirty flag at SUBMIT time as config overrides, so wandb logs them.
#   "dirty" = tracked files modified (untracked files ignored).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${SCRATCH:?SCRATCH is not set (are you on Euler?)}"
: "${CONDA_PREFIX:?activate the tdmpc2 conda env before launching}"
: "${CONDA_EXE:?conda is not initialised in this shell}"

SHA="$(git -C "$REPO" rev-parse HEAD)"
if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then DIRTY=true; else DIRTY=false; fi

# The job unpickles train() on the compute node via `python -m submitit...` from $SCRATCH, so the
# training package dir (common/, envs/, trainer/) must be importable there. sbatch exports the env.
export PYTHONPATH="$REPO/tdmpc2${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$SCRATCH/tdmpc2-opt"
cd "$SCRATCH/tdmpc2-opt"

exec python "$REPO/tdmpc2/train.py" -m hydra/launcher=euler \
  "hydra.sweep.dir=$SCRATCH/tdmpc2-opt/sweeps/\${now:%Y-%m-%d}/\${now:%H-%M-%S}" \
  "git_sha='$SHA'" "git_dirty='$DIRTY'" "$@"
