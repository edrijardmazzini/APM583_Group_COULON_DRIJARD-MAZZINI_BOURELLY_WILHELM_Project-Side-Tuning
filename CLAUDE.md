# CLAUDE.md — Contexte du projet

Projet de cours **APM583 Deep Learning (X, 3A, P2)** — groupe DRIJARD-MAZZINI, COULON, WILHELM, BOURELLY.
But : reproduire **Side-Tuning** (Zhang et al., 2019, arXiv 1912.13503) puis l'appliquer à **PatchCamelyon (PCam)**,
classification binaire d'images histologiques 96×96 (0 = sain, 1 = métastase), et le comparer à d'autres méthodes de transfert / PEFT.

Langue de travail : français (commentaires, logs, docstrings des scripts PCam).

## Le repo

- Remotes :
  - `origin` = repo du groupe `edrijardmazzini/APM583_Group_COULON_DRIJARD-MAZZINI_BOURELLY_WILHELM_Project-Side-Tuning` (public).
  - `upstream` = repo officiel `jozhang97/side-tuning` (lecture seule, ne jamais y pousser).
- Branches : le travail du groupe est sur la branche distante **`dependabot/pip/tensorflow-2.11.1`** (branche par défaut sur GitHub,
  nom hérité d'un bump dependabot ; contenu = uploads web « Add files via upload »). En local elle est suivie par la branche **`projet-pcam`**.
  `master` local/distant = code upstream seul.
- `side-tuning/` (sous-dossier, ignoré) = un **second clone imbriqué** de l'upstream (avec son propre `.git`), utilisé seulement pour
  récupérer `assets/pytorch/` (poids pré-entraînés). Ne pas le modifier / ne pas le commiter.
- `docs/` : papier (`side-tuning_paper_1912.13503v4.pdf`), `rapport/` (versions PDF du rapport), `latex/` (sources `.tex` : `main*.tex`, `report_pcam*.tex`, `section3_pcam.tex`).
- À la racine : `RAPPORT_projet_...pdf` (rapport rendu), `CODE_projet_...ipynb` et `Projet_SIDE-TUNING_...ipynb` (notebooks de rendu).

### Code upstream (ne pas modifier sauf besoin)
| Dossier | Rôle |
|---|---|
| `tlkit/` | Cœur Side-Tuning : `models/` (`sidetune_architecture.py`, `merge_operators.py`, `lifelong_framework.py`, `resnet_cifar.py`, `student_models.py`, `ewc.py`…), `data/datasets/` (iCIFAR, Taskonomy, ImageNet…) |
| `evkit/` | Envs RL / Habitat, losses, préprocessing (peu utilisé ici) |
| `tnt/` | torchnet (logger), installé en editable : `pip install -e tnt`. Importé dans nos scripts via `import tnt.torchnet as tnt` |
| `configs/` | Configs sacred des expériences du papier (icifar, taskonomy, rl, habitat…) |
| `scripts/train_*.py`, `run_*.sh`, `demo_icifar.py`, `demo_taskonomy.py`, `prep/` | Entraînements / démos du papier |
| `assets/pytorch/` | `resnet44-cifar.pth`, `distillation/fcn4-cifar.pth` (pour la démo iCIFAR) |

### Ajouts du groupe (sur la branche `projet-pcam` ; `emile_command.ipynb`, `figures/`, `figures_v2/`, `requirements_v2.txt` pas encore commités)
| Fichier | Rôle |
|---|---|
| `tlkit/data/datasets/pcam_datasets.py` | `PCAMDataset` (charge les .h5 **entièrement en RAM** pour éviter l'erreur pickle h5py sous Windows avec `num_workers>0`) + `get_pcam_datasets(data_dir)` (aug. flips, normalisation ImageNet) |
| `scripts/demo_pcam.py` | 1ʳᵉ expérience : features gelées vs finetune vs sidetune (10k train, 20 ep) |
| `scripts/demo_pcam_ablation.py` | Ablations : taille du side net (small/medium/large), merge (alpha/MLP/product), base (RN18/RN50). `demo_pcam_ablation_all.py` est **identique** (doublon) |
| `scripts/demo_pcam_optim.py` | Grille side size × epochs (5/10/20), base RN50 + merge MLP |
| `scripts/demo_pcam_benchmark.py` | Benchmark 7 méthodes (features, finetune, sidetune, LoRA, adapter, prompt tuning, BitFit), 10 ep / 20k train |
| `scripts/demo_pcam_final.py` | Benchmark final adapter vs finetune vs sidetune, 10 ep / 50k train, sauve checkpoints `.pth` |
| `scripts/generate_figures{,_v2,_v3}.py` | Figures du rapport LaTeX → `figures/`, `figures_v2/`, `figures_v3/` (v3 = la plus récente ; lit les JSON de `scripts/results/`, avec valeurs codées en dur en fallback, iCIFAR en dur) |
| `scripts/results_viewer{,_v2}.ipynb` | Visualisation des JSON de résultats |
| `scripts/Projet_SIDE-TUNING_group_...ipynb` | Notebook principal du projet (3 Mo, avec sorties) |
| `emile_command.ipynb` | Notebook d'install de l'env (`%pip install …`, `pip install -e tnt`) + tests. Attention : importe `pcam_dataset` (singulier) alors que le fichier s'appelle `pcam_datasets.py` |
| `scripts/parser.py`, `runner.py`, `visualizer.py` | **Vides** (placeholders) |
| `requirements_v2.txt` | Dépendances sans versions figées (l'original `requirements.txt` épingle torch 1.0 / tf 1.5, inutilisable) ; `requirements.txt` modifié : `sklearn` → `scikit-learn` |

### Architecture Side-Tuning retenue pour PCam (`SidetuneModel`)
Base ResNet-50 ImageNet **gelée** (2048 → `Linear` 512) + side net « Large » (4 conv+BN+ReLU → 512) →
concat (1024) → merge MLP (1024→512→512) → head `Linear(512, 2)`. ~2.9 M params entraînables.
(Le papier original utilise une fusion additive alpha ; l'ablation montre que le merge MLP est meilleur sur PCam.)

## Données
- Attendues dans `data/pcam/` (relatif à la racine du repo) : `training_split.h5`, `validation_split.h5`, `test_split.h5`,
  `camelyonpatch_level_2_split_{train,valid,test}_y.h5`.
- **`data/` est actuellement vide** sur cette machine → il faut re-télécharger PCam avant de relancer un entraînement.
- PCam complet : 262k train / 32k val ; les scripts travaillent sur des sous-ensembles (`--train_subset`, `--val_subset`).

## Lancer
Toujours depuis la racine du repo, en module :
```
.venv\Scripts\python.exe -m scripts.demo_pcam_final --epochs 10 --train_subset 50000
.venv\Scripts\python.exe -m scripts.demo_pcam_benchmark --methods features finetune sidetune
.venv\Scripts\python.exe scripts\generate_figures_v3.py
```
- Env : `.venv/` Python 3.8.10, torch 2.4.1+cu121, torchvision 0.19.1, h5py 3.11, numpy 1.24.4. Le `python` système est aussi 3.8.
- Sous Windows, forcer `PYTHONIOENCODING=utf8` si on imprime les JSON (accents / `←` dans les descriptions).
- Les scripts autres que `demo_pcam_final.py` écrivent leurs logs/JSON dans `/tmp/pcam_*` (chemins Linux, hérités de runs sur une autre machine/Colab) ; les JSON finaux ont ensuite été copiés dans `scripts/results/`.

## Résultats (dans `scripts/results/`)
| Fichier | Contenu clé (val acc) |
|---|---|
| `final_results.json` / `final_log.txt` (50k, 10 ep) | **adapter 88.40%** (507k params) · finetune 87.55% (23.5M) · sidetune 85.60% (2.9M) |
| `benchmark_results.json` (20k, 10 ep) | adapter 86.65 · finetune 86.10 · sidetune 82.65 · bitfit 82.65 · prompt 81.65 · lora 81.60 · features 80.85 |
| `ablation_all.json` | side small 79.3 / medium 77.05 / large 81.55 ; merge alpha 78.7 / **MLP 83.7** / product 81.3 ; base RN18 81.15 / RN50 82.5 |
| `ablation_side_size.json` | ancienne ablation side size (RN18 + alpha) |
| `optim_results.json` | grille 3 sides × {5,10,20} epochs (RN50 + MLP) |
| `final_{adapter,finetune,sidetune}.pth` | checkpoints (~100 Mo chacun) — **ne pas commiter** (taille) |
| `tensorboards/{demo,ablation,optim,benchmark,final}/` | logs TensorBoard de chaque série d'expériences |

Conclusion du rapport : sur PCam, side-tuning bat les features gelées et la plupart des PEFT, mais reste derrière adapter et finetune complet ; avantage = moins de paramètres que finetune et pas d'oubli de la base.

## Hors repo (dossier parent `Project_SIDE-TUNING/`, non versionné)
- `pcam_DRIJARD/` (~2.9 Go) : copies antérieures des scripts PCam (identiques à `scripts/`), runs bruts avec checkpoints
  (`pcam_optim/*.pth` = 9 modèles de la grille, `pcam_demo/*.pth`, `icifar_demo/model.pth`), leurs zips, `results_local/` (= `scripts/results/`).
- `vrac/` : anciennes versions des scripts `.py` et notebooks (brouillons, versions antérieures à celles de `scripts/`).

## Conventions pour Claude
- Ne pas toucher au code upstream sans raison ; les ajouts PCam sont des scripts autonomes (ils n'utilisent pas `configs/` ni sacred).
- Ne jamais commiter `.venv/`, `data/`, `*.pth` (hors `assets/pytorch/`), `*.zip`, ni le sous-dossier `side-tuning/` (tous dans `.gitignore`).
- Travailler sur `projet-pcam` ; pousser vers `origin` (`git push origin projet-pcam:dependabot/pip/tensorflow-2.11.1`) seulement sur demande. Jamais vers `upstream`.
