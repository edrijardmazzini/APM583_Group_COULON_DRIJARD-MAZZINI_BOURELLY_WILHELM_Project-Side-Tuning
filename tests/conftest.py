import os
import sys

import h5py
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SIZES = {'train': 40, 'valid': 20, 'test': 20}


@pytest.fixture
def fake_pcam(tmp_path):
    """Mini PCam synthétique : train aux noms officiels, val/test avec l'ancien nom d'images.

    L'image i est remplie de la valeur i % 256 et son label vaut i % 2 : on peut ainsi
    vérifier que chaque image reste associée au bon label.
    """
    legacy_x = {'valid': 'validation_split.h5', 'test': 'test_split.h5'}
    for split, n in SIZES.items():
        x = np.stack([np.full((96, 96, 3), i % 256, dtype=np.uint8) for i in range(n)])
        y = (np.arange(n) % 2).astype(np.uint8).reshape(n, 1, 1, 1)
        x_name = legacy_x.get(split, f'camelyonpatch_level_2_split_{split}_x.h5')
        with h5py.File(tmp_path / x_name, 'w') as f:
            f.create_dataset('x', data=x)
        with h5py.File(tmp_path / f'camelyonpatch_level_2_split_{split}_y.h5', 'w') as f:
            f.create_dataset('y', data=y)
    return str(tmp_path)
