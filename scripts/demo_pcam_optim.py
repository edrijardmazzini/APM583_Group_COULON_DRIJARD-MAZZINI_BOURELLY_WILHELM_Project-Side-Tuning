"""
demo_pcam_optim.py  —  Recherche de configuration : taille du side × nombre d'epochs
===================================================================================

Grille side ∈ {small, medium, large} × epochs ∈ {5, 10, 20}. Base ResNet-50 ImageNet gelée
(2048 → proj 512), merge MLP, Adam sans scheduler (comme en mars 2026).

Sorties : scripts/results/optim/seed<seed>/optim_results.json, log.txt, tensorboards/.

Usage:
    python -m scripts.demo_pcam_optim
    python -m scripts.demo_pcam_optim --sides small medium --epoch_list 5 10
"""

import os
from itertools import product

from pcam.cli import base_parser, setup
from pcam.models import build_sidetune
from pcam.train import results_table, run_method, save_json


def ascii_heatmap(grid, sides, epochs, log):
    best = max(v for row in grid.values() for v in row.values())
    log(f"  {'':12}" + ''.join(f"{'ep=' + str(e):>12}" for e in epochs))
    for s in sides:
        row = ''.join(f"{grid[s][e]:>9.2f}%{' ★' if abs(grid[s][e] - best) < 1e-9 else '  '}" for e in epochs)
        log(f"  {'side_' + s:<12}{row}")


def main():
    p = base_parser((__doc__ or '').strip().splitlines()[0], epochs=10, train_subset=20000, experiment='optim')
    p.add_argument('--sides', nargs='+', default=['small', 'medium', 'large'],
                   choices=['small', 'medium', 'large'])
    p.add_argument('--epoch_list', nargs='+', type=int, default=[5, 10, 20])
    args = p.parse_args()
    logger, device, dl_train, eval_loaders = setup(args)

    results, grid = [], {s: {} for s in args.sides}
    for side, n_ep in product(args.sides, sorted(args.epoch_list)):
        name = f'rn50_mlp_{side}_ep{n_ep:02d}'
        res = run_method(
            name, build_sidetune('resnet50', side, 'mlp').to(device),
            f"Base=RN50 | Merge=MLP | Side={side} | Epochs={n_ep}",
            dl_train, n_ep, args.lr, eval_loaders, device=device, scheduler=None,
            ckpt_path=os.path.join(args.out_dir, f'{name}.pth') if args.save_ckpt else None,
            log_dir=os.path.join(args.out_dir, 'tensorboards', name), logger=logger,
            extra={'name': name, 'side': side, 'seed': args.seed})
        results.append(res)
        grid[side][n_ep] = res['val_acc']

    logger.log(f"\n{'=' * 65}\n  RÉSULTATS — val accuracy (%)\n{'=' * 65}")
    ascii_heatmap(grid, args.sides, sorted(args.epoch_list), logger.log)
    logger.log('')
    results_table(results, list(eval_loaders), log=logger.log, key='name')
    save_json(results, os.path.join(args.out_dir, 'optim_results.json'))
    logger.close()


if __name__ == '__main__':
    main()
