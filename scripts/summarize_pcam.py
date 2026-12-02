"""
summarize_pcam.py  —  Moyenne ± écart-type sur plusieurs runs et tests de McNemar
=================================================================================

Chaque « run » est un dossier contenant results.json (ou un JSON d'eval_pcam.py) et,
pour McNemar, preds/<méthode>_test.npz. Les tests de McNemar (exacts, binomiaux) comparent
deux méthodes sur les mêmes images de test, run par run.

Usage:
    python -m scripts.summarize_pcam \
        --runs scripts/results/final_runs/seed1 scripts/results/final_runs/seed2 \
        --extra scripts/results/final_test_results.json:scripts/results/final_test_preds \
        --out scripts/results/final_summary.json
"""

import argparse
import itertools
import json
import os
from typing import Any, Dict

import numpy as np
from scipy.stats import binomtest

from pcam.train import save_json

METRICS = ['val_acc', 'val_auc', 'test_acc', 'test_auc', 'train_acc', 'n_params', 'time']


def load_run(results_json, preds_dir):
    with open(results_json, encoding='utf-8') as f:
        results = json.load(f)
    preds = {}
    for r in results:
        path = os.path.join(preds_dir, f"{r['method']}_test.npz") if preds_dir else None
        if path and os.path.exists(path):
            preds[r['method']] = np.load(path)
    return {r['method']: r for r in results}, preds


def mcnemar(labels, probs_a, probs_b):
    """Test exact de McNemar : b = A juste/B faux, c = A faux/B juste."""
    ok_a, ok_b = (probs_a >= 0.5) == labels, (probs_b >= 0.5) == labels
    b, c = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c > 0 else 1.0
    return {'a_only': b, 'b_only': c, 'p_value': float(p)}


def main():
    p = argparse.ArgumentParser(description=(__doc__ or '').strip().splitlines()[0])
    p.add_argument('--runs', nargs='*', default=[], help='dossiers avec results.json et preds/')
    p.add_argument('--extra', nargs='*', default=[], help='JSON[:dossier_preds] supplémentaires (ex. eval_pcam)')
    p.add_argument('--out', required=True)
    args = p.parse_args()

    runs = [(d, *load_run(os.path.join(d, 'results.json'), os.path.join(d, 'preds'))) for d in args.runs]
    for spec in args.extra:
        js, _, pdir = spec.partition(':')
        runs.append((js, *load_run(js, pdir or None)))

    methods = sorted({m for _, res, _ in runs for m in res})
    summary = {'runs': [name for name, _, _ in runs], 'methods': {}, 'mcnemar': []}
    print(f"{'méthode':<12}{'n':>3}  " + '  '.join(f'{k:>16}' for k in METRICS[:4]))
    for m in methods:
        rows = [res[m] for _, res, _ in runs if m in res]
        stats: Dict[str, Any] = {'n_runs': len(rows)}
        for k in METRICS:
            vals = [r[k] for r in rows if r.get(k) is not None]
            if vals:
                stats[k] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                            'values': vals}
        summary['methods'][m] = stats
        cells = [f"{stats[k]['mean']:7.2f} ± {stats[k]['std']:5.2f}" if k in stats else f"{'—':>16}" for k in METRICS[:4]]
        print(f"{m:<12}{len(rows):>3}  " + '  '.join(cells))

    for name, _, preds in runs:
        for a, b in itertools.combinations(sorted(preds), 2):
            if not np.array_equal(preds[a]['labels'], preds[b]['labels']):
                continue
            t = mcnemar(preds[a]['labels'], preds[a]['probs'], preds[b]['probs'])
            summary['mcnemar'].append({'run': name, 'a': a, 'b': b, **t})
            print(f"McNemar [{os.path.basename(name.rstrip('/'))}] {a} vs {b}: "
                  f"{a} seul juste={t['a_only']}, {b} seul juste={t['b_only']}, p={t['p_value']:.2e}")
    save_json(summary, args.out)
    print(f"JSON → {args.out}")


if __name__ == '__main__':
    main()
