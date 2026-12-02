"""
demo_pcam_ablation.py  —  Ablation de Side-Tuning sur PatchCamelyon
===================================================================

8 configurations en 3 groupes (Adam sans scheduler, 10 epochs, 20k train) :
  side_size : side small / medium / large   (base RN18, merge alpha)
  merge     : merge alpha / mlp / product   (base RN18, side medium)
  base      : base RN18 / RN50              (side medium, merge alpha)

Depuis la refonte, chaque configuration a sa propre base (en mars 2026 les configurations
partageaient un même encodeur, dont les statistiques BatchNorm dérivaient d'une config à
l'autre) et toutes voient le même sous-ensemble train/val (seed).

Sorties : scripts/results/ablation/seed<seed>/ablation_<groupe>.json, log.txt, tensorboards/.

Usage:
    python -m scripts.demo_pcam_ablation
    python -m scripts.demo_pcam_ablation --group merge --eval_test
"""

import os

from pcam.cli import base_parser, setup
from pcam.models import build_sidetune
from pcam.train import results_table, run_method, save_json

# nom : (groupe, base, side, merge, description)
CONFIGS = {
    'side_small':    ('side_size', 'resnet18', 'small',  'alpha',   "Side=Small  | Base=RN18 | Merge=Alpha"),
    'side_medium':   ('side_size', 'resnet18', 'medium', 'alpha',   "Side=Medium | Base=RN18 | Merge=Alpha  ← référence"),
    'side_large':    ('side_size', 'resnet18', 'large',  'alpha',   "Side=Large  | Base=RN18 | Merge=Alpha"),
    'merge_alpha':   ('merge',     'resnet18', 'medium', 'alpha',   "Side=Medium | Base=RN18 | Merge=Alpha  ← référence"),
    'merge_mlp':     ('merge',     'resnet18', 'medium', 'mlp',     "Side=Medium | Base=RN18 | Merge=MLP"),
    'merge_product': ('merge',     'resnet18', 'medium', 'product', "Side=Medium | Base=RN18 | Merge=Product"),
    'base_rn18':     ('base',      'resnet18', 'medium', 'alpha',   "Side=Medium | Base=RN18 | Merge=Alpha  ← référence"),
    'base_rn50':     ('base',      'resnet50', 'medium', 'alpha',   "Side=Medium | Base=RN50 (2048→512) | Merge=Alpha"),
}


def main():
    p = base_parser((__doc__ or '').strip().splitlines()[0], epochs=10, train_subset=20000, experiment='ablation')
    p.add_argument('--group', default='all', choices=['side_size', 'merge', 'base', 'all'])
    args = p.parse_args()
    logger, device, dl_train, eval_loaders = setup(args)

    results = []
    for name, (group, base, side, merge, desc) in CONFIGS.items():
        if args.group not in ('all', group):
            continue
        model = build_sidetune(base, side, merge).to(device)
        res = run_method(
            name, model, desc, dl_train, args.epochs, args.lr, eval_loaders, device=device,
            scheduler=None,
            ckpt_path=os.path.join(args.out_dir, f'ablation_{name}.pth') if args.save_ckpt else None,
            log_dir=os.path.join(args.out_dir, 'tensorboards', name), logger=logger,
            extra={'name': name, 'group': group, 'seed': args.seed})
        alpha = getattr(model.merge, 'alpha', None)
        res['alpha'] = float(alpha.clamp(0, 1).item()) if alpha is not None else None
        results.append(res)

    logger.log(f"\n{'=' * 65}\n  RÉSULTATS — ablation ({args.group})\n{'=' * 65}")
    results_table(results, list(eval_loaders), log=logger.log, key='name')
    save_json(results, os.path.join(args.out_dir, f'ablation_{args.group}.json'))
    logger.close()


if __name__ == '__main__':
    main()
