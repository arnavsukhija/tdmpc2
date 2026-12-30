#!/usr/bin/env python
"""
Compare the entropy_mode=upstream and entropy_mode=squashed runs with the published TD-MPC2 seeds.

  python scripts/plot_entropy_repro.py --upstream <exp_name> --squashed <exp_name> \
      --logs $SCRATCH/tdmpc2-opt/logs/cartpole-swingup-sparse

Reads <logs>/<seed>/<exp_name>/<run_id>/eval.csv (steps are agent steps) and
results/tdmpc2/<task>.csv (steps are already environment steps). Prints one row per seed and
writes a PNG. matplotlib is only needed for the PNG.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

ACTION_REPEAT = 2  # environment steps per agent step (dmcontrol)
REPORT_STEP = 500_000  # environment steps
THRESHOLD = 700
COLORS = {'published': '#8a8a8a', 'upstream': '#257de0', 'squashed': '#f47230'}


def read_published(path):
	seeds = defaultdict(list)
	with open(path) as f:
		for row in csv.DictReader(f):
			seeds[int(row['seed'])].append((int(row['step']), float(row['reward'])))
	return {seed: sorted(curve) for seed, curve in sorted(seeds.items())}


def read_eval(path):
	with open(path) as f:
		return [(int(float(row['step'])) * ACTION_REPEAT, float(row['episode_reward'])) for row in csv.DictReader(f)]


def read_arm(logs, exp_name):
	"""One curve per seed. Of several runs of a seed, the longest is used (newest on a tie)."""
	runs = defaultdict(list)
	for path in logs.glob(f'*/{exp_name}/**/eval.csv'):
		runs[int(path.relative_to(logs).parts[0])].append(path)
	if not runs:
		raise SystemExit(f'No eval.csv found under {logs}/*/{exp_name}/')
	curves = {}
	for seed, paths in sorted(runs.items()):
		path = max(paths, key=lambda p: (len(read_eval(p)), p.stat().st_mtime))
		for other in sorted(set(paths) - {path}):
			print(f'WARNING: {exp_name} seed {seed}: ignoring {other} (using {path})')
		curves[seed] = read_eval(path)
	return curves


def summarize(curve):
	at_report = dict(curve).get(REPORT_STEP)
	first = next((step for step, ret in curve if ret > THRESHOLD), None)
	return curve[-1][0], at_report, first


def fmt_step(step):
	return '-' if step is None else f'{step // 1000}k'


def report(arms):
	print(f'\nSteps are environment steps. Evaluations are 100k apart, so "first > {THRESHOLD}" is that coarse.')
	print(f'{"arm":<10} {"seed":>4} {"last eval":>9} {"return@" + fmt_step(REPORT_STEP):>12} {"first > " + str(THRESHOLD):>12}')
	for name, curves in arms.items():
		solved = 0
		for seed, curve in curves.items():
			last, at_report, first = summarize(curve)
			solved += first is not None and first <= REPORT_STEP
			ret = 'n/a' if at_report is None else f'{at_report:.1f}'
			first_str = fmt_step(first) if first is None or first <= REPORT_STEP else fmt_step(first) + ' (late)'
			print(f'{name:<10} {seed:>4} {fmt_step(last):>9} {ret:>12} {first_str:>12}')
		short = sum(curve[-1][0] < REPORT_STEP for curve in curves.values())
		note = f' ({short} run(s) end before {fmt_step(REPORT_STEP)})' if short else ''
		print(f'{name}: {solved}/{len(curves)} seeds above {THRESHOLD} by {fmt_step(REPORT_STEP)}{note}\n')


def plot(arms, task, out):
	import matplotlib
	matplotlib.use('Agg')
	import matplotlib.pyplot as plt

	fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
	for ax, name in zip(axes, ('upstream', 'squashed')):
		for label, curves, style in (('published', arms['published'], '--'), (name, arms[name], '-')):
			for i, curve in enumerate(curves.values()):
				steps, returns = zip(*[(s, r) for s, r in curve if s <= REPORT_STEP])
				ax.plot(steps, returns, style, color=COLORS[label], lw=1.5, marker='o', ms=4,
					label=f'{label} ({len(curves)} seeds)' if i == 0 else None)
		ax.axhline(THRESHOLD, color='#bbbbbb', lw=0.8, ls=':', zorder=0)
		ax.set_title(f'entropy_mode={name}')
		ax.set_xlabel('environment steps')
		ax.xaxis.set_major_formatter(lambda x, _: f'{x / 1000:.0f}k')
		ax.spines[['top', 'right']].set_visible(False)
		ax.grid(axis='y', color='#eeeeee')
		ax.legend(frameon=False, loc='upper left')
	axes[0].set_ylabel('evaluation return')
	axes[0].set_ylim(-20, 1000)
	fig.suptitle(task)
	fig.tight_layout()
	fig.savefig(out, dpi=150)
	print(f'Wrote {out}')


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument('--logs', type=Path, required=True, help='the task folder that holds one folder per seed')
	parser.add_argument('--upstream', required=True, help='exp_name of the upstream arm')
	parser.add_argument('--squashed', required=True, help='exp_name of the squashed arm')
	parser.add_argument('--task', default='cartpole-swingup-sparse')
	parser.add_argument('--out', default='entropy_repro.png')
	args = parser.parse_args()

	published = Path(__file__).resolve().parents[1] / 'results' / 'tdmpc2' / f'{args.task}.csv'
	arms = {
		'published': read_published(published),
		'upstream': read_arm(args.logs, args.upstream),
		'squashed': read_arm(args.logs, args.squashed),
	}
	report(arms)
	try:
		plot(arms, args.task, args.out)
	except ImportError:
		print('matplotlib is not installed: no PNG (pip install matplotlib, or copy the logs and run elsewhere).')


if __name__ == '__main__':
	main()
