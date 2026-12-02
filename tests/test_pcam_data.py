import os

import numpy as np
import pytest

from pcam.data import PCAMDataset, make_dataset, make_loader, resolve_paths, subset_indices


def test_resolve_paths_both_conventions(fake_pcam):
    x, y = resolve_paths('train', fake_pcam)
    assert os.path.basename(x) == 'camelyonpatch_level_2_split_train_x.h5'
    x, y = resolve_paths('val', fake_pcam)
    assert os.path.basename(x) == 'validation_split.h5'
    assert os.path.basename(y) == 'camelyonpatch_level_2_split_valid_y.h5'


def test_resolve_paths_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_paths('train', str(tmp_path))


def test_subset_indices_deterministic():
    a, b = subset_indices(1000, 100, seed=3), subset_indices(1000, 100, seed=3)
    assert np.array_equal(a, b) and len(np.unique(a)) == 100 and np.all(np.diff(a) > 0)
    assert not np.array_equal(a, subset_indices(1000, 100, seed=4))
    assert np.array_equal(subset_indices(50, None), np.arange(50))
    assert np.array_equal(subset_indices(50, 80), np.arange(50))


@pytest.mark.parametrize('in_memory', [True, False])
def test_dataset_images_match_labels(fake_pcam, in_memory):
    x, y = resolve_paths('train', fake_pcam)
    idx = np.array([1, 7, 8, 30])
    ds = PCAMDataset(x, y, indices=idx, in_memory=in_memory)
    assert len(ds) == 4
    for k, i in enumerate(idx):
        image, label = ds[k]
        assert image.shape == (96, 96, 3) and image[0, 0, 0] == i
        assert label == i % 2


def test_unsorted_indices_and_block_reads(fake_pcam, monkeypatch):
    import pcam.data as data
    monkeypatch.setattr(data, '_READ_BLOCK', 3)  # force plusieurs blocs
    x, y = resolve_paths('train', fake_pcam)
    idx = np.array([30, 2, 17, 5])
    ds = PCAMDataset(x, y, indices=idx)
    assert [int(ds[k][0][0, 0, 0]) for k in range(4)] == list(idx)


def test_make_loader_deterministic(fake_pcam):
    def first_batch(seed):
        xb, yb = next(iter(make_loader('train', n=16, seed=seed, batch_size=8, data_dir=fake_pcam)))
        return xb.numpy(), yb.numpy()
    a, b = first_batch(0), first_batch(0)
    assert np.array_equal(a[1], b[1])
    assert a[0].shape == (8, 3, 96, 96)


def test_eval_dataset_has_no_augmentation(fake_pcam):
    ds = make_dataset('test', data_dir=fake_pcam)
    img, _ = ds[3]
    assert np.allclose(img.numpy(), ds[3][0].numpy())
