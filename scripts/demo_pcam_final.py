"""
demo_pcam_final.py  —  Benchmark final : Adapter vs Finetune vs Sidetune
=======================================================================

Les 3 meilleures méthodes du benchmark, sur 50k images train, 10 epochs, Adam + cosine
(lr/10 pour le fine-tuning complet). Modèles : pcam/models.py ; boucle : pcam/train.py.

Sorties (défaut scripts/results/final_runs/seed<seed>/) : results.json, log.txt,
preds/<méthode>_<split>.npz (probas pour McNemar / ROC), tensorboards/, et final_<méthode>.pth
avec --save_ckpt. Les résultats de mars 2026 restent dans scripts/results/final_*.

Usage:
    python -m scripts.demo_pcam_final --seed 1 --eval_test --save_ckpt
    python -m scripts.demo_pcam_final --methods sidetune --epochs 1 --train_subset 512   # smoke test
"""

import json
import os

from pcam.cli import base_parser, setup
from pcam.models import build_model, describe
from pcam.train import results_table, run_method, save_json, set_seed

METHODS = ['adapter', 'finetune', 'sidetune']


def main():
    p = base_parser((__doc__ or '').strip().splitlines()[0], epochs=10, train_subset=50000, experiment='final_runs')
    p.add_argument('--methods', nargs='+', default=METHODS, choices=METHODS)
    p.add_argument('--resume', action='store_true',
                   help='saute les méthodes dont result_<méthode>.json existe déjà dans out_dir')
    args = p.parse_args()
    logger, device, dl_train, eval_loaders = setup(args)

    n_train = len(dl_train.dataset)  # type: ignore[arg-type]
    results = []
    for m in args.methods:
        partial = os.path.join(args.out_dir, f'result_{m}.json')
        if args.resume and os.path.exists(partial):
            with open(partial, encoding='utf-8') as f:
                results.append(json.load(f))
            logger.log(f"\n  [{m.upper()}] déjà fait → {partial}")
            continue
        # Même initialisation et même ordre de mélange pour chaque méthode, quel que soit l'ordre des runs
        set_seed(args.seed)
        if dl_train.generator is not None:
            dl_train.generator.manual_seed(args.seed)
        lr = args.lr / 10 if m == 'finetune' else args.lr
        res = run_method(
            m, build_model(m).to(device), describe(m), dl_train, args.epochs, lr, eval_loaders,
            device=device, scheduler='cosine',
            ckpt_path=os.path.join(args.out_dir, f'final_{m}.pth') if args.save_ckpt else None,
            preds_dir=os.path.join(args.out_dir, 'preds'),
            log_dir=os.path.join(args.out_dir, 'tensorboards', m), logger=logger,
            extra={'seed': args.seed, 'train_subset': n_train, 'lr': lr})
        save_json(res, partial)
        results.append(res)

    logger.log(f"\n{'=' * 65}\n  RÉSULTATS FINAUX — seed {args.seed}\n{'=' * 65}")
    results_table(results, list(eval_loaders), log=logger.log)
    save_json(results, os.path.join(args.out_dir, 'results.json'))
    logger.log(f"\n  JSON → {os.path.join(args.out_dir, 'results.json')}")
    logger.close()


if __name__ == '__main__':
    main()
