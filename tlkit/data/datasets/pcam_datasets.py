# tlkit/data/datasets/pcam_datasets.py
"""Compatibilité : le chargement de PCam vit désormais dans pcam/data.py."""

from pcam.data import PCAMDataset, get_pcam_datasets, make_dataset, make_loader  # noqa: F401

__all__ = ['PCAMDataset', 'get_pcam_datasets', 'make_dataset', 'make_loader']
