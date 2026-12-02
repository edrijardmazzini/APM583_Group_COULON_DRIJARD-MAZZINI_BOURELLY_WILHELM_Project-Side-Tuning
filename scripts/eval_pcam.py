"""
eval_pcam.py  —  Évalue des checkpoints PCam sur val et/ou test (sans réentraîner)
=================================================================================

Le modèle est déduit du nom du fichier (final_<m>.pth, benchmark_<m>.pth, model_<m>.pth)
ou donné par --model. Les poids sont chargés en mode strict, sans télécharger ImageNet.

Usage:
    python -m scripts.eval_pcam --ckpt scripts/results/final_adapter.pth scripts/results/final_finetune.pth \
        scripts/results/final_sidetune.pth --splits val test --out scripts/results/final_test_results.json \
        --preds_dir scripts/results/final_test_preds
"""

import argparse
import os
import re

import numpy as np
import torch

from pcam import DATA_DIR
from pcam.data import make_loader
from pcam.models import MODELS, build_model
from pcam.train import evaluate, get_device, save_json

_PATTERN = re.compile(r'^(?:final|benchmark|model)_(\w+?)\.pth$')


def infer_model(path):
    m = _PATTERN.match(os.path.basename(path))
    if not m or m.group(1) not in MODELS:
        raise ValueError(f"impossible de déduire le modèle de {path} : utiliser --model")
    return m.group(1)


def main():
    p = argparse.ArgumentParser(description=(__doc__ or '').strip().splitlines()[0])
    p.add_argument('--ckpt', nargs='+', required=True)
    p.add_argument('--model', default=None, choices=sorted(MODELS), help='sinon déduit du nom du fichier')
    p.add_argument('--splits', nargs='+', default=['test'], choices=['val', 'test'])
    p.add_argument('--n', type=int, default=0, help='taille du sous-ensemble (0 = split complet)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--data_dir', default=DATA_DIR)
    p.add_argument('--out', required=True, help='fichier JSON de sortie')
    p.add_argument('--preds_dir', default=None, help='sauvegarde probas/labels (.npz) par modèle et split')
    args = p.parse_args()

    device = get_device()
    loaders = {s: make_loader(s, n=args.n or None, seed=args.seed, batch_size=args.batch_size,
                              shuffle=False, data_dir=args.data_dir) for s in args.splits}
    results = []
    for path in args.ckpt:
        name = args.model or infer_model(path)
        model = build_model(name, pretrained=False)
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        res = {'method': name, 'ckpt': os.path.relpath(path)}
        for split, loader in loaders.items():
            ev = evaluate(model, loader, device, return_preds=args.preds_dir is not None, desc=f'{split} [{name}]')
            res.update({f'{split}_acc': ev['acc'], f'{split}_loss': ev['loss'],
                        f'{split}_auc': ev['auc'], f'{split}_n': ev['n']})
            if args.preds_dir:
                os.makedirs(args.preds_dir, exist_ok=True)
                np.savez_compressed(os.path.join(args.preds_dir, f'{name}_{split}.npz'),
                                    probs=ev['probs'], labels=ev['labels'])
        print('  ' + name.ljust(12) + '  '.join(
            f"{s}={res[f'{s}_acc']:.2f}% (AUC {res[f'{s}_auc']:.3f}, n={res[f'{s}_n']})" for s in loaders))
        results.append(res)
    save_json(results, args.out)
    print(f"JSON → {args.out}")


if __name__ == '__main__':
    main()
