# CLAUDE.md

Projet APM583 Deep Learning (X 3A) — groupe DRIJARD-MAZZINI, COULON, WILHELM, BOURELLY.
Reproduire **Side-Tuning** (Zhang et al. 2019) puis l'appliquer à **PatchCamelyon** (histologie 96×96, binaire)
et le comparer à finetune / features / LoRA / adapter / BitFit / prompt tuning. Langue de travail : français.

Détails (arborescence, rôle de chaque script, résultats, dossier parent) → skill `codebase-overview`.
Lancer un entraînement / régénérer les figures → skill `run-pcam-experiment`.

## Stack
- Env : `.venv/` Python 3.8.10, versions figées dans `requirements-pcam.txt` (torch 2.4.1+cu121). Windows (Git Bash / PowerShell).
  `import torch` peut être bloqué par une stratégie Windows de contrôle des applications (asmjit.dll) : à débloquer par l'utilisateur.
- Code du groupe : paquet `pcam/` (data, models, train, cli) + `scripts/demo_pcam*.py`, `eval_pcam.py`, `summarize_pcam.py`,
  `generate_figures_v*.py`. Le reste (`tlkit/`, `evkit/`, `tnt/`, `configs/`, `scripts/train_*`) = code upstream, ne pas modifier sans raison.
- Données dans `data/pcam/` (noms officiels Zenodo `camelyonpatch_level_2_split_*_{x,y}.h5`).
- Tests : `tests/` (pytest, données synthétiques). Résultats de mars 2026 = fichiers à la racine de `scripts/results/` ;
  nouveaux runs = `scripts/results/<expérience>/seed<seed>/`.

## Commandes (depuis la racine, en module)
```
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\python.exe -m scripts.demo_pcam_final --seed 1 --eval_test --save_ckpt
.venv\Scripts\python.exe -m scripts.eval_pcam --ckpt scripts\results\final_sidetune.pth --splits val test --out <json>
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
