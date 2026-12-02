"""
demo_pcam_benchmark.py  —  Benchmark de 7 méthodes de transfert sur PCam
=======================================================================

Mêmes paramètres pour tous (10 epochs, 20k train, 2k val, Adam + cosine, lr/10 pour finetune) :
features, finetune, sidetune, lora, adapter, prompt_tuning, bitfit (voir pcam/models.py).

LoRA : depuis la refonte, LoRA est appliqué aux convolutions du RN50. La version de mars 2026
ciblait des couches Linear absentes : son résultat équivalait à « features ».

Sorties : scripts/results/benchmark/seed<seed>/benchmark_results.json, log.txt, tensorboards/.

Usage:
    python -m scripts.demo_pcam_benchmark
    python -m scripts.demo_pcam_benchmark --methods features finetune sidetune lora --eval_test
"""

import os

from pcam.cli import base_parser, setup
from pcam.models import build_model, describe
from pcam.train import results_table, run_method, save_json

ALL_METHODS = ['features', 'finetune', 'sidetune', 'lora', 'adapter', 'prompt_tuning', 'bitfit']


def main():
    p = base_parser((__doc__ or '').strip().splitlines()[0], epochs=10, train_subset=20000, experiment='benchmark')
    p.add_argument('--methods', nargs='+', default=ALL_METHODS, choices=ALL_METHODS)
    args = p.parse_args()
    logger, device, dl_train, eval_loaders = setup(args)

    results = []
    for m in args.methods:
        lr = args.lr / 10 if m == 'finetune' else args.lr
        res = run_method(
            m, build_model(m).to(device), describe(m), dl_train, args.epochs, lr, eval_loaders,
            device=device, scheduler='cosine',
            ckpt_path=os.path.join(args.out_dir, f'benchmark_{m}.pth') if args.save_ckpt else None,
            log_dir=os.path.join(args.out_dir, 'tensorboards', m), logger=logger,
            extra={'seed': args.seed, 'lr': lr})
        res['acc_per_Mparam'] = res['val_acc'] / (res['n_params'] / 1e6)
        results.append(res)

    logger.log(f"\n{'=' * 65}\n  RÉSULTATS — triés par val accuracy\n{'=' * 65}")
    results_table(results, list(eval_loaders), log=logger.log)
    best_eff = max(results, key=lambda r: r['acc_per_Mparam'])
    logger.log(f"\n  ⚡ Meilleure efficacité : {best_eff['method']} ({best_eff['acc_per_Mparam']:.1f} acc/M params)")
    save_json(results, os.path.join(args.out_dir, 'benchmark_results.json'))
    logger.close()


if __name__ == '__main__':
    main()
