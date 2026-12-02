# CLAUDE.md

Projet APM583 Deep Learning (X 3A) — groupe DRIJARD-MAZZINI, COULON, WILHELM, BOURELLY.
Reproduire **Side-Tuning** (Zhang et al. 2019) puis l'appliquer à **PatchCamelyon** (histologie 96×96, binaire)
et le comparer à finetune / features / LoRA / adapter / BitFit / prompt tuning. Langue de travail : français.

Détails (arborescence, rôle de chaque script, résultats, dossier parent) → skill `codebase-overview`.
Lancer un entraînement / régénérer les figures → skill `run-pcam-experiment`.

## Stack
- Env : `.venv/` Python 3.8.10, torch 2.4.1+cu121, torchvision 0.19.1, h5py, numpy 1.24. Windows (Git Bash / PowerShell).
- Code du groupe : `scripts/demo_pcam*.py`, `scripts/generate_figures_v3.py`, `tlkit/data/datasets/pcam_datasets.py`.
  Le reste (`tlkit/`, `evkit/`, `tnt/`, `configs/`, `scripts/train_*`) = code upstream, ne pas modifier sans raison.
- Données attendues dans `data/pcam/*.h5` — **actuellement absentes**.
- Pas de suite de tests propre au projet (seulement `tnt/test/`, upstream, pytest).

## Commandes (depuis la racine, en module)
```
.venv\Scripts\python.exe -m scripts.demo_pcam_final --epochs 10 --train_subset 50000
.venv\Scripts\python.exe scripts\generate_figures_v3.py
.venv\Scripts\python.exe -m pytest tnt/test -q
```
Imprimer des JSON avec accents : `PYTHONIOENCODING=utf8`.

## Git
- `origin` = repo du groupe (GitHub `edrijardmazzini/APM583_Group_..._Project-Side-Tuning`), branche par défaut
  `dependabot/pip/tensorflow-2.11.1` (suivie en local par `projet-pcam`). `upstream` = `jozhang97/side-tuning` : ne jamais y pousser.
- Push : `git push origin projet-pcam:dependabot/pip/tensorflow-2.11.1`, seulement sur demande.
- Ne jamais commiter `.venv/`, `data/`, `*.pth` (hors `assets/pytorch/`), `*.zip`, ni le clone imbriqué `side-tuning/` (déjà dans `.gitignore`).

## Délégation (sous-agents `.claude/agents/`)
Exploration large → `explorer` ; tests / smoke test → `test-runner` ; lecture de logs ou résultats → `log-analyzer`.

## Conventions
- Scripts PCam autonomes (argparse, pas de sacred ni `configs/`), résultats JSON + logs dans `scripts/results/`.
- Éviter les sorties volumineuses : pas de `ls -R`/`find` sur `.venv`, `side-tuning/`, `scripts/results/tensorboards` ;
  `git status --short | head` plutôt que `git status` complet.

# Compact instructions
Lors d'un /compact, conserver :
- décisions prises et pourquoi ;
- fichiers créés/modifiés (chemins) et branche courante ;
- état des runs / tests (commande, résultat chiffré, erreurs) ;
- prochaines étapes et ce qui attend l'accord de l'utilisateur.
Abandonner : sorties brutes de commandes, listings de fichiers, contenu des fichiers déjà lus.
