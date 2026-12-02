"""Code partagé des expériences PatchCamelyon (données, modèles, entraînement).

    from pcam.data import make_loader
    from pcam.models import build_model
    from pcam.train import set_seed, fit, evaluate
"""

import os
import sys

# Sortie console en UTF-8 (sous Windows, une sortie redirigée est en cp1252 et plante sur « → », « ± »…)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR = os.path.join(REPO_DIR, 'data', 'pcam')
RESULTS_DIR = os.path.join(REPO_DIR, 'scripts', 'results')
