import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from pcam.train import evaluate, fit, roc_auc, run_method, set_seed


def test_roc_auc_known_values():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert roc_auc([0, 1], [0.2, 0.9]) == 1.0
    assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert np.isnan(roc_auc([1, 1], [0.2, 0.3]))


def _toy_loader(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, 8, 8, generator=g)
    y = (x.mean(dim=(1, 2, 3)) > 0).long()
    return DataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)


def _toy_model():
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 2))


def test_fit_and_evaluate_learn_simple_task():
    set_seed(0)
    model = _toy_model()
    dl = _toy_loader()
    res = fit(model, dl, epochs=30, lr=1e-2, device=torch.device('cpu'), scheduler='cosine')
    ev = evaluate(model, dl, torch.device('cpu'), return_preds=True)
    assert res['train_acc_last'] > 90 and ev['acc'] > 90 and ev['auc'] > 0.95
    assert ev['n'] == 64 and ev['probs'].shape == (64,)


def test_seed_makes_training_reproducible():
    accs = []
    for _ in range(2):
        set_seed(1)
        model = _toy_model()
        fit(model, _toy_loader(), epochs=3, lr=1e-2, device=torch.device('cpu'))
        accs.append(evaluate(model, _toy_loader(), torch.device('cpu'))['loss'])
    assert accs[0] == accs[1]


def test_run_method_writes_preds(tmp_path):
    set_seed(0)
    res = run_method('toy', _toy_model(), 'toy model', _toy_loader(), 2, 1e-2,
                     {'val': _toy_loader(seed=1), 'test': _toy_loader(seed=2)},
                     device=torch.device('cpu'), preds_dir=str(tmp_path), ckpt_path=str(tmp_path / 'toy.pth'))
    assert {'val_acc', 'test_acc', 'test_auc', 'n_params', 'train_acc'} <= set(res)
    assert (tmp_path / 'toy_test.npz').exists() and (tmp_path / 'toy.pth').exists()
