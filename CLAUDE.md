# Optimistic TD-MPC2 (Phase 1 of an ETH–Cambridge project)

Fork of nicklashansen/tdmpc2. We add SOMBRL-style optimism: an ensemble of M latent
dynamics heads, epistemic bonus sigma = ensemble disagreement, reward r + lam * sigma / sigma0
used in MPPI (_estimate_value) and in the TD target. Later: SIGReg on the latent and a
flag for reward/value gradients into the encoder.

## Invariants (never break)
- Every change is behind a config flag. With ens_size=1, lam=0, sigreg_coef=0,
  simnorm=true, latent_grad=value_aware, entropy_mode=upstream the code must behave exactly like stock tdmpc2.
  The config default is entropy_mode=squashed (the first release's policy entropy); use it in every arm,
  baselines included.
- Rollouts (planning and the consistency unroll) use the ensemble MEAN. Each head is
  trained with MSE against the stop-grad next latent at every unroll step.
- sigma is recomputed at every update with the current ensemble. Never store intrinsic
  reward in the replay buffer.
- Bonus normalizer (flag bonus_norm). Default `sigma0`: measured ONCE, right after the seed-step pretraining
  updates, never a running mean. `peak`: largest EMA (bonus_ema=0.99) of the batch-mean sigma since the end of
  pretraining, so the bonus can fall; it never decreases unless bonus_peak_halflife > 0, and the denominator is at least the
  current batch mean. `std`: running std of sigma (ablation only: the bonus never fades). Bonus is always off
  (sigma0=inf) during the seed-step pretraining.
- Sign: the bonus is ADDED to reward (optimism). tests/test_sign.py must pass
  (to be written with the bonus).
- Single-task only. Do not touch multitask code paths.

## Workflow
- Never commit to main directly. Branch feat/<name> off main; merge back by pull request
  once its tests and checks pass, then delete the branch.
- Use merge commits (no squash or rebase), so git SHAs logged in wandb stay reachable.
- Tag main when a milestone check passes (e.g. m1-pass).
- Run `pytest tests/` before every commit, once tests/ exists (added with the first
  optimism feature).
- Smoke test with a short Euler job (steps=5000). A local CPU run does not work yet:
  train.py asserts CUDA.
- Training happens on Euler, launched with `scripts/euler_launch.sh` (Hydra's submitit
  launcher), never on login nodes. work_dir, wandb dir and sweep dir live under $SCRATCH.
- `scripts/euler_launch.sh` gives every job its own work_dir subfolder (`run_id`), so jobs
  never overwrite each other. Still give each config variant its own `exp_name`: it sets the
  wandb group. Without the script, runs with equal task, seed and exp_name share a work_dir.
- The 24 h job limit kills a run without saving `final.pt`; the script defaults to
  `save_freq=50000` so the latest weights survive in `models/ckpt_<step>.pt`.
- Every run logs to wandb (project optimistic-tdmpc2) with git SHA, dirty flag and config.
- Keep diffs small; one feature per commit.