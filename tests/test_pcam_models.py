import os

import pytest
import torch

from pcam import RESULTS_DIR
from pcam.models import MODELS, build_model, build_sidetune, n_trainable

# Nombres de paramètres entraînables des JSON de mars 2026 (scripts/results/*.json)
EXPECTED_PARAMS = {'features': 4098, 'finetune': 23512130, 'sidetune': 2931458,
                   'adapter': 507394, 'bitfit': 30658, 'prompt_tuning': 672770}


@pytest.mark.parametrize('name', sorted(MODELS))
def test_forward_shape(name):
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 96, 96))
    assert out.shape == (2, 2)


@pytest.mark.parametrize('name,expected', sorted(EXPECTED_PARAMS.items()))
def test_trainable_params_match_march_results(name, expected):
    assert n_trainable(build_model(name, pretrained=False)) == expected


def test_lora_actually_adds_parameters():
    lora = n_trainable(build_model('lora', pretrained=False))
    assert lora > EXPECTED_PARAMS['features'] + 100_000


@pytest.mark.parametrize('side,merge,expected', [
    ('small', 'alpha', 53699), ('medium', 'alpha', 160323), ('large', 'alpha', 1094915)])
def test_ablation_param_counts(side, merge, expected):
    assert n_trainable(build_sidetune('resnet18', side, merge, pretrained=False)) == expected


@pytest.mark.parametrize('method', ['adapter', 'finetune', 'sidetune'])
def test_march_checkpoints_load_strictly(method):
    path = os.path.join(RESULTS_DIR, f'final_{method}.pth')
    if not os.path.exists(path):
        pytest.skip(f'{path} absent')
    model = build_model(method, pretrained=False)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
