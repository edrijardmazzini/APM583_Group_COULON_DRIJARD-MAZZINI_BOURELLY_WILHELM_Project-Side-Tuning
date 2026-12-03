---
name: codebase-overview
description: Carte détaillée du dépôt side-tuning / PCam — où se trouve un script, un modèle ou un résultat, rôle de chaque fichier ajouté par le groupe, architecture Side-Tuning retenue, chiffres des résultats (val acc, params), contenu de docs/ et du dossier parent. À charger avant d'explorer le code ou de répondre à « où est X », « comment est organisé le projet », « quels sont les résultats ».
---

# Carte du dépôt side-tuning (PCam)

## Code upstream (jozhang97/side-tuning)
| Dossier | Rôle |
|---|---|
| `tlkit/` | Cœur Side-Tuning : `models/` (`sidetune_architecture.py`, `merge_operators.py`, `lifelong_framework.py`, `resnet_cifar.py`, `student_models.py`, `ewc.py`…), `data/datasets/` (iCIFAR, Taskonomy, ImageNet…) |
| `evkit/` | Envs RL / Habitat, losses, préprocessing (peu utilisé) |
| `tnt/` | torchnet (logger), installé en editable (`pip install -e tnt`), importé via `import tnt.torchnet as tnt` |
| `configs/` | Configs sacred des expériences du papier |
| `scripts/train_*.py`, `run_*.sh`, `demo_icifar.py`, `demo_taskonomy.py`, `prep/` | Entraînements / démos du papier |
| `assets/pytorch/` | `resnet44-cifar.pth`, `distillation/fcn4-cifar.pth` (démo iCIFAR) |

## Ajouts du groupe
| Fichier | Rôle |
|---|---|
| `pcam/data.py` | `PCAMDataset` (indices + `in_memory` : ne charge en RAM que le sous-ensemble), `resolve_paths` (noms Zenodo officiels ou anciens), `make_loader(split, n, seed)` déterministe, `get_transform` |
| `pcam/models.py` | Tous les modèles + registre `build_model(name, pretrained)` : features, finetune, sidetune (`SidetuneMLPModel`), lora (convs), adapter, prompt_tuning, bitfit, *_rn18 ; `build_sidetune(base, side, merge)` pour ablation/optim. Noms de sous-modules identiques aux anciens scripts → `final_*.pth` se rechargent en strict |
| `pcam/train.py` | `set_seed`, `fit` (Adam, cosine optionnel, clip 1.0), `evaluate` (acc, loss moyenne, AUC, probas), `run_method`, `results_table`, `TeeLogger` |
| `pcam/cli.py` | Arguments communs (`--seed --eval_test --save_ckpt --*_subset --out_dir`) et `setup()` |
| `tlkit/data/datasets/pcam_datasets.py` | Ré-export de `pcam.data` (compatibilité) |
| `scripts/demo_pcam.py` | 1ʳᵉ expérience RN18 : features / finetune / sidetune alpha (10k train, 20 ep) |
| `scripts/demo_pcam_ablation.py` | Ablations : side small/medium/large, merge alpha/MLP/product, base RN18/RN50 (une base neuve par config) |
| `scripts/demo_pcam_optim.py` | Grille side × epochs (5/10/20), RN50 + merge MLP |
| `scripts/demo_pcam_benchmark.py` | 7 méthodes, 10 ep / 20k (LoRA corrigé : sur convolutions) |
| `scripts/demo_pcam_final.py` | Final adapter / finetune / sidetune, 10 ep / 50k, sorties `scripts/results/final_runs/seed<s>/` (+ `preds/*.npz`) |
| `scripts/eval_pcam.py` | Évalue des `.pth` sur val/test complets sans réentraîner |
| `scripts/summarize_pcam.py` | Moyenne ± écart-type multi-runs + McNemar exact sur les prédictions test |
| `tests/` | pytest : données synthétiques, formes et nb de params des modèles, chargement strict des checkpoints de mars, boucle d'entraînement |
| `scripts/generate_figures{,_v2,_v3}.py` | Figures du rapport → `figures*/` (v3 = la plus récente ; lit les JSON de `scripts/results/`, fallback codé en dur ; iCIFAR en dur) |
| `scripts/results_viewer{,_v2}.ipynb` | Visualisation des JSON |
| `Projet_SIDE-TUNING_...ipynb` (racine et `scripts/`), `CODE_projet_...ipynb` | Notebooks de rendu (~3 Mo, avec sorties) |
| `emile_command.ipynb` | Install de l'env + tests (notebook) |
| `requirements-pcam.txt` | Versions figées de l'env PCam (`requirements*.txt` = upstream / anciennes listes) |
| `README.md` | README du projet PCam ; README upstream → `docs/README_upstream.md` |
| `docs/` | Papier (`side-tuning_paper_1912.13503v4.pdf`), `rapport/` (PDF), `latex/` (`main*.tex`, `report_pcam*.tex`, `section3_pcam.tex`) |
| `latex/` | Projet LaTeX compilable du rapport : `main.tex` (+ `main_v2`, `main_last_test`, `otherversion`), `polytechnique.sty`, logos, figures (`fig*`, `*_training_history.jpeg`…), `main.pdf`. Son `main.tex` diffère de `docs/latex/main.tex` |
| `RAPPORT_projet_...pdf` | Rapport rendu |

Résultats de mars 2026 : JSON à la racine de `scripts/results/` (runs uniques, sans seed, val 2 000 images ; le « LoRA » de mars n'injectait rien = features). Nouveaux runs : `scripts/results/<expérience>/seed<seed>/`.

## Architecture Side-Tuning PCam (`pcam.models.SidetuneMLPModel`)
ResNet-50 ImageNet **gelé** (2048 → `Linear` 512) + side net « Large » (4 conv+BN+ReLU → 512) → concat 1024 →
merge MLP (1024→512→512) → `Linear(512, 2)`. ~2,9 M params entraînables. (Le papier utilise une fusion alpha ; le MLP gagne sur PCam.)

## Résultats (`scripts/results/`)
| Fichier | Val acc |
|---|---|
| `final_results.json`, `final_log.txt` (50k, 10 ep) | **adapter 88.40 %** (507k params) · finetune 87.55 % (23.5M) · sidetune 85.60 % (2.9M) |
| `benchmark_results.json` (20k, 10 ep) | adapter 86.65 · finetune 86.10 · sidetune 82.65 · bitfit 82.65 · prompt 81.65 · lora 81.60 · features 80.85 |
| `final_runs/seed{1,2}/` (results.json, preds/, log) | seed 1 : adapter 87.90 / ft 85.95 / st 84.50 (val) · test 84.52 / 81.40 / 83.55 ; seed 2 : val 86.65 / 87.85 / 86.60 · test 83.89 / 84.50 / 84.51 |
| `final_summary.json` (mars + seeds 1-2, McNemar) | **test** adapter 83.6±1.1 · ft 83.3±1.7 · st 83.6±0.9 (AUC st 0.938±0.002, la meilleure) → égalité sur le test |
| `final_test_results.json`, `final_test_preds/` | checkpoints de mars sur val et test complets |
| `final_full/seed0/`, `final_full/summary.json` (train complet 262k, 10 ep, `--lazy --num_workers 4`) | val st 89.40 / adapter 88.15 / ft 86.90 · test 82.76 / 82.82 / 82.55 (McNemar p > 0.1) → égalité, pas mieux qu'à 50k |
| `benchmark/seed0/` | LoRA corrigé (convs, 638k) val 87.40 / test 83.19 ; features val 80.95 / test 77.77 |
| `ablation_all.json` | side small 79.3 / medium 77.05 / large 81.55 ; merge alpha 78.7 / **MLP 83.7** / product 81.3 ; base RN18 81.15 / RN50 82.5 |
| `ablation_side_size.json` | ancienne ablation side size (RN18 + alpha) |
| `optim_results.json` | grille 3 sides × {5,10,20} epochs |
| `final_*.pth` | checkpoints (~100 Mo, ignorés par git) |
| `tensorboards/{demo,ablation,optim,benchmark,final}/` | logs TensorBoard |

Conclusion du rapport : side-tuning bat les features gelées et la plupart des PEFT, reste derrière adapter et finetune en validation mais fait jeu égal sur le test (3 runs) avec la plus faible variance ; avantage = moins de paramètres que finetune et base intacte. Figures : `figures_v4/` (`generate_figures_v4.py`, fig6-8 = seeds, params vs test, ROC).

## Dossier parent `Project_SIDE-TUNING/` (non versionné)
- `pcam_DRIJARD/` (~2,9 Go) : anciennes copies des scripts (identiques), runs bruts avec checkpoints (`pcam_optim/*.pth` = 9 modèles de la grille, `pcam_demo/*.pth`, `icifar_demo/model.pth`), zips, `results_local/`.
- `vrac/` : brouillons et anciennes versions de scripts et notebooks.
- `side-tuning/side-tuning/` : clone upstream imbriqué (pour `assets/pytorch/`), ignoré.
