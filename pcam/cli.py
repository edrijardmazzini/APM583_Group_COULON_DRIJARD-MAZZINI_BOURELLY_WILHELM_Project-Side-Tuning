"""Arguments et préparation communs aux scripts scripts/demo_pcam*.py."""

import argparse
import os

from pcam import DATA_DIR, RESULTS_DIR
from pcam.data import make_loader
from pcam.train import TeeLogger, get_device, set_seed


def base_parser(description, epochs, train_subset, experiment):
    """Arguments partagés ; les valeurs par défaut reprennent celles de chaque script d'origine."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--epochs', type=int, default=epochs)
    p.add_argument('--train_subset', type=int, default=train_subset, help='0 = split complet')
    p.add_argument('--val_subset', type=int, default=2000, help='0 = split complet (32 768)')
    p.add_argument('--test_subset', type=int, default=0, help='0 = split complet (32 768)')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=0, help='seed des sous-ensembles, du mélange et des poids')
    p.add_argument('--eval_test', action='store_true', help='évalue aussi sur le jeu de test')
    p.add_argument('--save_ckpt', action='store_true', help='sauvegarde les poids (.pth)')
    p.add_argument('--lazy', action='store_true',
                   help='lit le train à la volée depuis le h5 au lieu de le charger en RAM (split complet)')
    p.add_argument('--num_workers', type=int, default=0, help='workers du DataLoader train')
    p.add_argument('--data_dir', default=DATA_DIR)
    p.add_argument('--out_dir', default=None,
                   help=f'défaut : scripts/results/{experiment}/seed<seed>')
    p.set_defaults(experiment=experiment)
    return p


def setup(args):
    """Seed, dossier de sortie, logger, device et loaders (train, puis {'val', 'test'?})."""
    set_seed(args.seed)
    args.out_dir = args.out_dir or os.path.join(RESULTS_DIR, args.experiment, f'seed{args.seed}')
    os.makedirs(args.out_dir, exist_ok=True)
    logger = TeeLogger(os.path.join(args.out_dir, 'log.txt'), mode='a' if getattr(args, 'resume', False) else 'w')
    device = get_device()

    def loader(split, n, shuffle, **kw):
        return make_loader(split, n=n or None, seed=args.seed, batch_size=args.batch_size,
                           shuffle=shuffle, data_dir=args.data_dir, **kw)

    dl_train = loader('train', args.train_subset, True, in_memory=not args.lazy, num_workers=args.num_workers)
    eval_loaders = {'val': loader('val', args.val_subset, False)}
    if args.eval_test:
        eval_loaders['test'] = loader('test', args.test_subset, False)

    logger.log('=' * 65)
    logger.log(f"  {args.experiment.upper()}  —  seed={args.seed}  device={device}")
    sizes = {'train': dl_train, **eval_loaders}
    logger.log(f"  Epochs={args.epochs} | "
               + ' | '.join(f"{s.capitalize()}={len(dl.dataset)}" for s, dl in sizes.items()))  # type: ignore[arg-type]
    logger.log(f"  Sorties → {args.out_dir}")
    logger.log('=' * 65)
    return logger, device, dl_train, eval_loaders
