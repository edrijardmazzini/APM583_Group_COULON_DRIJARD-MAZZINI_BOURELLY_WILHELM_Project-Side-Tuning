---
name: run-pcam-experiment
description: Procédure pour lancer ou relancer un entraînement PCam (demo_pcam, ablation, optim, benchmark, final), vérifier les données, suivre le run sans saturer le contexte, récupérer les résultats JSON et régénérer les figures du rapport. À utiliser dès qu'on demande d'entraîner, relancer une expérience, comparer des méthodes ou mettre à jour les figures.
---

# Lancer une expérience PCam

1. **Données** : vérifier `data/pcam/` (6 fichiers : `training_split.h5`, `validation_split.h5`, `test_split.h5`,
   `camelyonpatch_level_2_split_{train,valid,test}_y.h5`). S'ils manquent, s'arrêter et demander à l'utilisateur
   (téléchargement de plusieurs Go : son accord est nécessaire).
2. **Choisir le script** (`scripts/`) :
   - `demo_pcam_final.py --methods adapter finetune sidetune --epochs 10 --train_subset 50000` (référence du rapport) ;
   - `demo_pcam_benchmark.py --methods ... --epochs 10 --train_subset 20000` ;
   - `demo_pcam_optim.py --sides small medium large --epoch_list 5 10 20` ;
   - `demo_pcam_ablation.py --group <side|merge|base|all>`.
   Smoke test rapide d'abord : `--epochs 1 --train_subset 256`.
3. **Lancer** depuis la racine : `.venv\Scripts\python.exe -m scripts.<script> ...`. Un run complet dure 5 à 30 min (GPU) :
   le lancer **en arrière-plan** et rediriger vers un fichier (`> scripts/results/run_<nom>.log 2>&1`) ; ne jamais lire la
   sortie tqdm complète, seulement `tail -n 40` du log.
4. **Résultats** : `demo_pcam_final.py` écrit dans `scripts/results/` (`final_results.json`, `final_log.txt`, `final_*.pth`,
   `tensorboards/final/`). Les autres scripts écrivent dans `/tmp/pcam_*` → copier le JSON dans `scripts/results/`.
   Pour résumer : sous-agent `log-analyzer`.
5. **Figures** : `.venv\Scripts\python.exe scripts\generate_figures_v3.py` → `figures_v3/` (lit les JSON de `scripts/results/`).
6. Ne pas commiter les `.pth` (ignorés) ; commiter JSON, log texte et figures si l'utilisateur le demande.
