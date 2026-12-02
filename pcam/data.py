"""Chargement de PatchCamelyon (images 96x96 RGB, 0 = sain, 1 = métastase).

Deux conventions de noms sont acceptées dans le dossier de données :
- officielle (Zenodo 2546921) : camelyonpatch_level_2_split_{train,valid,test}_{x,y}.h5
- historique du projet         : {training,validation,test}_split.h5 pour les images

Par défaut seules les images du sous-ensemble demandé sont chargées en RAM
(le split train complet pèse ~7,2 Go). Le mode `in_memory=False` lit à la volée.
"""

import os
from typing import Any, Tuple, cast

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms

from pcam import DATA_DIR

SPLITS = ('train', 'val', 'test')
_OFFICIAL = {'train': 'train', 'val': 'valid', 'test': 'test'}
_LEGACY_X = {'train': 'training_split.h5', 'val': 'validation_split.h5', 'test': 'test_split.h5'}
_READ_BLOCK = 8192

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transform(train):
    """Augmentation (flips) en entraînement, normalisation ImageNet dans tous les cas."""
    steps = [transforms.ToPILImage()]
    if train:
        steps += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


def resolve_paths(split, data_dir=DATA_DIR):
    """Retourne (x_path, y_path) pour un split, quelle que soit la convention de noms."""
    if split not in SPLITS:
        raise ValueError(f"split inconnu : {split!r} (attendu : {SPLITS})")
    official = f'camelyonpatch_level_2_split_{_OFFICIAL[split]}'
    y_path = os.path.join(data_dir, f'{official}_y.h5')
    for x_name in (f'{official}_x.h5', _LEGACY_X[split]):
        x_path = os.path.join(data_dir, x_name)
        if os.path.exists(x_path):
            break
    else:
        raise FileNotFoundError(
            f"Images PCam '{split}' introuvables dans {data_dir} "
            f"(attendu {official}_x.h5 ou {_LEGACY_X[split]})")
    if not os.path.exists(y_path):
        raise FileNotFoundError(f"Labels PCam introuvables : {y_path}")
    return x_path, y_path


def _first_dataset(h5file):
    """Premier dataset d'un fichier h5 (les fichiers PCam n'en contiennent qu'un)."""
    return cast(h5py.Dataset, h5file[list(h5file.keys())[0]])


def subset_indices(n_total, n=None, seed=0):
    """Indices triés d'un sous-ensemble aléatoire déterministe (tout le split si n est None)."""
    if n is None or n <= 0 or n >= n_total:
        return np.arange(n_total)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_total, size=n, replace=False))


class PCAMDataset(Dataset):
    """Dataset PCam.

    x_path, y_path : fichiers h5 (images (N,96,96,3) uint8 ; labels (N,1,1,1)).
    indices        : indices du split à exposer (None = tout le split).
    in_memory      : True = ne charge en RAM que ces indices ; False = lecture paresseuse.
    """

    def __init__(self, x_path, y_path, transform=None, indices=None, in_memory=True):
        self.x_path = x_path
        self.transform = transform
        self.in_memory = in_memory
        self._fx = None

        with h5py.File(y_path, 'r') as fy:
            labels = _first_dataset(fy)[:].reshape(-1).astype(np.int64)
        with h5py.File(x_path, 'r') as fx:
            n_total = _first_dataset(fx).shape[0]
        if len(labels) != n_total:
            raise ValueError(f"{x_path} ({n_total}) et {y_path} ({len(labels)}) n'ont pas la même taille")

        self.indices = np.arange(n_total) if indices is None else np.asarray(indices, dtype=np.int64)
        self.labels = labels[self.indices]
        self.data = self._load(self.indices) if in_memory else None

    def _load(self, indices):
        """Lit par blocs contigus et ne garde que les indices demandés."""
        with h5py.File(self.x_path, 'r') as fx:
            ds = _first_dataset(fx)
            if len(indices) == ds.shape[0]:
                return ds[:]
            out = np.empty((len(indices),) + ds.shape[1:], dtype=ds.dtype)
            order = np.argsort(indices, kind='stable')
            sorted_idx = indices[order]
            pos = 0
            for start in range(0, ds.shape[0], _READ_BLOCK):
                stop = min(start + _READ_BLOCK, ds.shape[0])
                end = np.searchsorted(sorted_idx, stop, side='left')
                if end > pos:
                    block = ds[start:stop]
                    out[order[pos:end]] = block[sorted_idx[pos:end] - start]
                    pos = end
                if pos == len(sorted_idx):
                    break
            return out

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i) -> Tuple[Any, int]:
        image: Any
        if self.in_memory:
            image = self.data[i]
        else:
            if self._fx is None:  # ouvert à la volée, dans chaque processus
                self._fx = h5py.File(self.x_path, 'r')
            image = _first_dataset(self._fx)[int(self.indices[i])]
        label = int(self.labels[i])
        if self.transform is not None:
            image = self.transform(image)
        return image, label

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_fx'] = None  # un handle h5py ne se sérialise pas
        return state


def make_dataset(split, n=None, seed=0, data_dir=DATA_DIR, train_aug=None, in_memory=True):
    """Dataset d'un split avec sous-ensemble déterministe."""
    x_path, y_path = resolve_paths(split, data_dir)
    with h5py.File(y_path, 'r') as fy:
        n_total = _first_dataset(fy).shape[0]
    indices = subset_indices(n_total, n, seed)
    aug = (split == 'train') if train_aug is None else train_aug
    return PCAMDataset(x_path, y_path, transform=get_transform(aug), indices=indices, in_memory=in_memory)


def make_loader(split, n=None, seed=0, batch_size=64, shuffle=None, data_dir=DATA_DIR,
                in_memory=True, num_workers=0):
    """DataLoader déterministe : même (split, n, seed) => mêmes images, même ordre de mélange."""
    ds = make_dataset(split, n=n, seed=seed, data_dir=data_dir, in_memory=in_memory)
    shuffle = (split == 'train') if shuffle is None else shuffle
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=False, generator=generator)


def get_pcam_datasets(data_dir=DATA_DIR):
    """Compatibilité avec l'ancienne API : (train, val, test) complets, en mémoire."""
    return tuple(make_dataset(s, data_dir=data_dir) for s in SPLITS)
