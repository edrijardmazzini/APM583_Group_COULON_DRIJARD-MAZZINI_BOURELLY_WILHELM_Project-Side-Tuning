"""Code partagé des expériences PatchCamelyon (données, modèles, entraînement).

    from pcam.data import make_loader
    from pcam.models import build_model
    from pcam.train import set_seed, fit, evaluate
"""

import os

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR = os.path.join(REPO_DIR, 'data', 'pcam')
RESULTS_DIR = os.path.join(REPO_DIR, 'scripts', 'results')
