"""
demo_pcam.py  —  Première expérience Side-Tuning sur PatchCamelyon (ResNet-18)
==============================================================================

Classification binaire (0 = tissu sain, 1 = métastase), 3 méthodes, Adam sans scheduler :
  features : ResNet-18 gelé + tête linéaire
  finetune : ResNet-18 entièrement entraînable
  sidetune : base RN18 gelée + side Medium + fusion alpha apprise

Sorties : scripts/results/demo/seed<seed>/results.json, log.txt, tensorboards/.

Usage:
    python -m scripts.demo_pcam
    python -m scripts.demo_pcam --method sidetune --epochs 20 --train_subset 50000
"""

import os

from pcam.cli import base_parser, setup
from pcam.models import build_model, describe
from pcam.train import results_table, run_method, save_json

METHODS = {'features': 'features_rn18', 'finetune': 'finetune_rn18', 'sidetune': 'sidetune_rn18'}


def main():
    p = base_parser((__doc__ or '').strip().splitlines()[0], epochs=20, train_subset=10000, experiment='demo')
    p.add_argument('--method', default='all', choices=list(METHODS) + ['all'])
    args = p.parse_args()
    logger, device, dl_train, eval_loaders = setup(args)

    methods = list(METHODS) if args.method == 'all' else [args.method]
    results = []
    for m in methods:
        model = build_model(METHODS[m]).to(device)
        res = run_method(
            m, model, describe(METHODS[m]), dl_train, args.epochs, args.lr, eval_loaders,
            device=device, scheduler=None,
            ckpt_path=os.path.join(args.out_dir, f'model_{m}.pth') if args.save_ckpt else None,
            log_dir=os.path.join(args.out_dir, 'tensorboards', m), logger=logger,
            extra={'seed': args.seed})
        if m == 'sidetune':
            res['alpha'] = float(model.merge.alpha.clamp(0, 1).item())
            logger.log(f"  alpha (poids de la base) = {res['alpha']:.3f}  (1 = base seule, 0 = side seul)")
        results.append(res)

    logger.log(f"\n{'=' * 65}\n  RÉSUMÉ\n{'=' * 65}")
    results_table(results, list(eval_loaders), log=logger.log)
    save_json(results, os.path.join(args.out_dir, 'results.json'))
    logger.close()


if __name__ == '__main__':
    main()
