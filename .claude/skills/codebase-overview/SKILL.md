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
| `tlkit/data/datasets/pcam_datasets.py` | `PCAMDataset` (charge les .h5 entièrement en RAM pour éviter l'erreur pickle h5py sous Windows avec `num_workers>0`) + `get_pcam_datasets(data_dir)` (flips, normalisation ImageNet) |
| `scripts/demo_pcam.py` | 1ʳᵉ expérience : features gelées vs finetune vs sidetune (10k train, 20 ep) |
| `scripts/demo_pcam_ablation.py` | Ablations : side net small/medium/large, merge alpha/MLP/product, base RN18/RN50. `demo_pcam_ablation_all.py` est un **doublon identique** |
| `scripts/demo_pcam_optim.py` | Grille side size × epochs (5/10/20), RN50 + merge MLP |
| `scripts/demo_pcam_benchmark.py` | 7 méthodes (features, finetune, sidetune, LoRA, adapter, prompt tuning, BitFit), 10 ep / 20k |
| `scripts/demo_pcam_final.py` | Final adapter vs finetune vs sidetune, 10 ep / 50k, sauve des checkpoints `.pth` |
| `scripts/generate_figures{,_v2,_v3}.py` | Figures du rapport → `figures*/` (v3 = la plus récente ; lit les JSON de `scripts/results/`, fallback codé en dur ; iCIFAR en dur) |
| `scripts/results_viewer{,_v2}.ipynb` | Visualisation des JSON |
| `Projet_SIDE-TUNING_...ipynb` (racine et `scripts/`), `CODE_projet_...ipynb` | Notebooks de rendu (~3 Mo, avec sorties) |
| `emile_command.ipynb` | Install de l'env + tests. Importe `pcam_dataset` (singulier) alors que le fichier s'appelle `pcam_datasets.py` |
| `scripts/parser.py`, `runner.py`, `visualizer.py` | Vides (placeholders) |
| `requirements_v2.txt` | Dépendances sans versions figées (`requirements.txt` épingle torch 1.0 / tf 1.5, inutilisable) |
| `docs/` | Papier (`side-tuning_paper_1912.13503v4.pdf`), `rapport/` (PDF), `latex/` (`main*.tex`, `report_pcam*.tex`, `section3_pcam.tex`) |
| `latex/` | Projet LaTeX compilable du rapport : `main.tex` (+ `main_v2`, `main_last_test`, `otherversion`), `polytechnique.sty`, logos, figures (`fig*`, `*_training_history.jpeg`…), `main.pdf`. Son `main.tex` diffère de `docs/latex/main.tex` |
| `RAPPORT_projet_...pdf` | Rapport rendu |

Les scripts autres que `demo_pcam_final.py` écrivent dans `/tmp/pcam_*` (chemins hérités) ; les JSON ont été copiés dans `scripts/results/`.

## Architecture Side-Tuning PCam (`SidetuneModel`, `demo_pcam_final.py` / `demo_pcam_benchmark.py`)
ResNet-50 ImageNet **gelé** (2048 → `Linear` 512) + side net « Large » (4 conv+BN+ReLU → 512) → concat 1024 →
merge MLP (1024→512→512) → `Linear(512, 2)`. ~2,9 M params entraînables. (Le papier utilise une fusion alpha ; le MLP gagne sur PCam.)

## Résultats (`scripts/results/`)
| Fichier | Val acc |
|---|---|
| `final_results.json`, `final_log.txt` (50k, 10 ep) | **adapter 88.40 %** (507k params) · finetune 87.55 % (23.5M) · sidetune 85.60 % (2.9M) |
| `benchmark_results.json` (20k, 10 ep) | adapter 86.65 · finetune 86.10 · sidetune 82.65 · bitfit 82.65 · prompt 81.65 · lora 81.60 · features 80.85 |
| `ablation_all.json` | side small 79.3 / medium 77.05 / large 81.55 ; merge alpha 78.7 / **MLP 83.7** / product 81.3 ; base RN18 81.15 / RN50 82.5 |
| `ablation_side_size.json` | ancienne ablation side size (RN18 + alpha) |
| `optim_results.json` | grille 3 sides × {5,10,20} epochs |
| `final_*.pth` | checkpoints (~100 Mo, ignorés par git) |
| `tensorboards/{demo,ablation,optim,benchmark,final}/` | logs TensorBoard |

Conclusion du rapport : side-tuning bat les features gelées et la plupart des PEFT, mais reste derrière adapter et finetune ; avantage = moins de paramètres que finetune et base intacte.

## Dossier parent `Project_SIDE-TUNING/` (non versionné)
- `pcam_DRIJARD/` (~2,9 Go) : anciennes copies des scripts (identiques), runs bruts avec checkpoints (`pcam_optim/*.pth` = 9 modèles de la grille, `pcam_demo/*.pth`, `icifar_demo/model.pth`), zips, `results_local/`.
- `vrac/` : brouillons et anciennes versions de scripts et notebooks.
- `side-tuning/side-tuning/` : clone upstream imbriqué (pour `assets/pytorch/`), ignoré.
