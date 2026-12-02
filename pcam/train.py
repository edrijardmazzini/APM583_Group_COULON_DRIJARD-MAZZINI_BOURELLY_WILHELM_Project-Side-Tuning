"""Boucle d'entraînement / évaluation commune aux scripts PCam.

Reprend la boucle de scripts/demo_pcam_final.py (Adam, cosine optionnel, clip de gradient 1.0)
et ajoute : seed global, évaluation sur n'importe quel split (accuracy, loss moyenne, AUC),
sauvegarde des prédictions pour les tests statistiques.

Différences avec les JSON de mars 2026 :
- `val_loss` est maintenant la vraie loss moyenne par image (avant : loss / taille de batch,
  donc ~64 fois plus petite) ;
- `train_acc` reste l'accuracy cumulée sur toutes les epochs (comme avant) ;
  `train_acc_last` donne celle de la dernière epoch.
"""

import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from pcam.models import n_trainable


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed, deterministic=True):
    """Fixe les seeds Python, NumPy et PyTorch (CPU et GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class TeeLogger:
    """Écrit dans le terminal et dans un fichier texte."""
    def __init__(self, filepath, mode='w'):
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        self.file = open(filepath, mode, encoding='utf-8')

    def log(self, msg=''):
        print(msg)
        self.file.write(msg + '\n')
        self.file.flush()

    def close(self):
        self.file.close()


def roc_auc(labels, scores):
    """AUC ROC par la statistique de Mann-Whitney (ex aequo gérés par rangs moyens)."""
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(scores, kind='mergesort')
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _tb_writer(log_dir):
    if not log_dir:
        return None
    try:
        from tensorboardX import SummaryWriter
    except ImportError:
        return None
    os.makedirs(log_dir, exist_ok=True)
    return SummaryWriter(log_dir)


def fit(model, dl_train, epochs, lr, device=None, scheduler='cosine', desc='train', log_dir=None):
    """Entraîne `model` ; retourne train_acc (cumulée), train_acc_last et le temps (s)."""
    device = device or get_device()
    model.to(device).train(True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if scheduler == 'cosine' else None
    writer = _tb_writer(log_dir)

    correct_all = seen_all = 0
    correct = seen = 0
    start = time.time()
    for epoch in range(epochs):
        correct = seen = 0
        loss_sum = 0.0
        for x, y in tqdm(dl_train, desc=f'  Ep{epoch:02d}/{epochs} [{desc}]', leave=False):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            correct += (logits.argmax(1) == y).sum().item()
            seen += y.numel()
            loss_sum += loss.item() * y.numel()
        if sched is not None:
            sched.step()
        correct_all += correct
        seen_all += seen
        if writer is not None:
            writer.add_scalar('train/loss', loss_sum / max(seen, 1), epoch)
            writer.add_scalar('train/accuracy', 100.0 * correct / max(seen, 1), epoch)
    if writer is not None:
        writer.close()
    return {
        'train_acc': 100.0 * correct_all / max(seen_all, 1),
        'train_acc_last': 100.0 * correct / max(seen, 1),
        'time': round(time.time() - start),
    }


@torch.no_grad()
def evaluate(model, loader, device=None, return_preds=False, desc='eval'):
    """Accuracy (%), loss moyenne, AUC ; avec return_preds, ajoute probas (classe 1) et labels."""
    device = device or get_device()
    model.to(device).train(False)
    probs, labels, loss_sum = [], [], 0.0
    for x, y in tqdm(loader, desc=f'  {desc}', leave=False):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction='sum').item()
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        labels.append(y.cpu().numpy())
    probs, labels = np.concatenate(probs), np.concatenate(labels)
    out = {
        'acc': float(100.0 * ((probs >= 0.5) == labels).mean()),
        'loss': float(loss_sum / len(labels)),
        'auc': roc_auc(labels, probs),
        'n': int(len(labels)),
    }
    if return_preds:
        out['probs'], out['labels'] = probs, labels
    return out


def run_method(name, model, description, dl_train, epochs, lr, eval_loaders, device=None,
               scheduler='cosine', ckpt_path=None, preds_dir=None, log_dir=None, logger=None, extra=None):
    """Entraîne puis évalue un modèle sur chaque loader de `eval_loaders` ({'val': dl, 'test': dl}).

    Retourne un dict compatible avec les JSON historiques (method, val_acc, val_loss, train_acc,
    n_params, time) enrichi de {split}_auc, {split}_n et des champs de `extra`.
    """
    log = logger.log if logger else print
    device = device or get_device()
    n_params = n_trainable(model)
    log(f"\n{'─' * 65}\n  [{name.upper()}]  {description}\n  Trainable params : {n_params:,}\n{'─' * 65}")

    res = {'method': name, 'description': description}
    res.update(fit(model, dl_train, epochs, lr, device, scheduler, desc=name, log_dir=log_dir))
    for split, loader in eval_loaders.items():
        ev = evaluate(model, loader, device, return_preds=preds_dir is not None, desc=f'{split} [{name}]')
        res[f'{split}_acc'], res[f'{split}_loss'] = ev['acc'], ev['loss']
        res[f'{split}_auc'], res[f'{split}_n'] = ev['auc'], ev['n']
        if preds_dir is not None:
            os.makedirs(preds_dir, exist_ok=True)
            np.savez_compressed(os.path.join(preds_dir, f'{name}_{split}.npz'),
                                probs=ev['probs'], labels=ev['labels'])
    res['n_params'] = n_params
    res['epochs'] = epochs
    if extra:
        res.update(extra)

    scores = '  '.join(f"{s}={res[f'{s}_acc']:.2f}% (AUC {res[f'{s}_auc']:.3f})" for s in eval_loaders)
    log(f"  ✓ train={res['train_acc']:.2f}%  {scores}  {res['time']}s")
    if ckpt_path:
        os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)
        torch.save(model.state_dict(), ckpt_path)
        log(f"  Checkpoint → {ckpt_path}")
    return res


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def results_table(results, splits, log=print, key='method'):
    """Tableau récapitulatif trié par accuracy du premier split."""
    first = splits[0]
    head = ''.join(f"{s.capitalize() + ' Acc':>10}" for s in splits)
    log(f"  {'Méthode':<22}{head}{'Train Acc':>11}{'Params':>12}{'Time':>7}")
    log(f"  {'─' * (22 + 10 * len(splits) + 30)}")
    best = max(r[f'{first}_acc'] for r in results)
    for r in sorted(results, key=lambda r: r[f'{first}_acc'], reverse=True):
        accs = ''.join(f"{r[f'{s}_acc']:>9.2f}%" for s in splits)
        mark = ' ★' if abs(r[f'{first}_acc'] - best) < 1e-9 else ''
        log(f"  {r[key]:<22}{accs}{r['train_acc']:>10.2f}%{r['n_params']:>12,}{r['time']:>6}s{mark}")
