---
name: run-pcam-experiment
description: Procédure pour lancer ou relancer un entraînement PCam (demo_pcam, ablation, optim, benchmark, final), vérifier les données, suivre le run sans saturer le contexte, récupérer les résultats JSON et régénérer les figures du rapport. À utiliser dès qu'on demande d'entraîner, relancer une expérience, comparer des méthodes ou mettre à jour les figures.
---

# Lancer une expérience PCam

1. **Données** : vérifier `data/pcam/` (noms officiels Zenodo `camelyonpatch_level_2_split_{train,valid,test}_{x,y}.h5` ;
   les anciens `training_split.h5`, etc. sont aussi acceptés). S'ils manquent, s'arrêter et demander à l'utilisateur
   (téléchargement d'environ 7 Go : son accord est nécessaire).
2. **Choisir le script** (`scripts/`, options communes dans `pcam/cli.py`) :
   - `demo_pcam_final --seed <s> --eval_test --save_ckpt` (adapter, finetune, sidetune ; 50k, 10 ep) ;
   - `demo_pcam_benchmark --methods ... --seed <s> --eval_test` (20k, 10 ep) ;
   - `demo_pcam_optim`, `demo_pcam_ablation --group <side|merge|base|all>`.
   Options utiles : `--train_subset 0` (split complet), `--test_subset 0` (test complet, défaut),
   `--lazy --num_workers 4` (lecture h5 à la volée, **obligatoire pour le train complet** : 7,2 Go sinon),
   `--resume` (final : saute les méthodes dont `result_<m>.json` existe).
   Smoke test d'abord : `--epochs 1 --train_subset 512`.
3. **Lancer** depuis la racine : `.venv\Scripts\python.exe -m scripts.<script> ...`.
   Durées (RTX 4050) : ~19 min par méthode à 50k, ~55-77 min au train complet.
   Pour un run long, utiliser un **processus Windows détaché** (`Start-Process` sur Git Bash `C:\Program Files\Git\bin\bash.exe`,
   pas le `bash.exe` de WSL) avec `--resume` : un processus lancé depuis la session meurt avec elle.
   Ne jamais lire la sortie tqdm ; seulement `tail` de `log.txt`.
4. **Résultats** : `scripts/results/<expérience>/seed<s>/` (`results.json`, `result_<m>.json`, `log.txt`, `preds/*.npz`,
   `tensorboards/`, `*.pth` ignorés par git). Résumé multi-runs + McNemar :
   `python -m scripts.summarize_pcam --runs <dirs> [--extra json:preds_dir] --out <json>`. Lecture des logs : sous-agent `log-analyzer`.
5. **Figures** : `python -m scripts.generate_figures_v4` → `figures_v4/` (lit `scripts/results/final_summary.json`).
   Le rapport inclut les figures copiées à plat dans `latex/`.
6. Ne pas commiter les `.pth` ; commiter JSON, logs, preds et figures si l'utilisateur le demande.
