# Side-Tuning sur PatchCamelyon

Projet du cours **APM583 Deep Learning** (École polytechnique, 3A).
Groupe : Drijard-Mazzini, Coulon, Wilhelm, Bourelly.

Nous reproduisons **Side-Tuning** ([Zhang et al., 2019](https://arxiv.org/abs/1912.13503)) puis nous l'appliquons à
**PatchCamelyon (PCam)** : classification binaire d'images histologiques 96×96 (0 = tissu sain, 1 = métastase).
Nous le comparons à d'autres façons d'adapter un ResNet-50 ImageNet : features gelées, fine-tuning complet,
LoRA, adapters, BitFit et prompt tuning.

Ce dépôt est un fork de [jozhang97/side-tuning](https://github.com/jozhang97/side-tuning). Le README d'origine est
dans [docs/README_upstream.md](docs/README_upstream.md) ; le papier, le rapport et ses sources sont dans `docs/` et `latex/`.

## Principe

Side-tuning garde le réseau pré-entraîné **gelé** (la base B) et entraîne un petit réseau **à côté** (le side S).
Les deux représentations sont fusionnées puis classées : `y = T(merge(B(x), S(x)))`.
La base n'est jamais modifiée, donc rien n'est « oublié ».

Configuration retenue pour PCam (`pcam.models.SidetuneMLPModel`) :
- base ResNet-50 ImageNet gelée, projetée de 2048 à 512 dimensions ;
- side « Large » : 4 couches de convolution avec BatchNorm, sortie 512 ;
- fusion par MLP sur la concaténation (1024 → 512 → 512), puis une tête linéaire à 2 sorties ;
- environ 2,9 M de paramètres entraînables.

## Installation

```
python -m venv .venv
.venv\Scripts\pip install -r requirements-pcam.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

Données : les 6 fichiers `camelyonpatch_level_2_split_{train,valid,test}_{x,y}.h5` de
[Zenodo 2546921](https://zenodo.org/records/2546921) (licence CC0, environ 7 Go compressés), décompressés dans `data/pcam/`.
Les anciens noms `training_split.h5`, `validation_split.h5` et `test_split.h5` sont aussi acceptés.

## Utilisation

Toutes les commandes se lancent depuis la racine du dépôt.

| Commande | Expérience |
|---|---|
| `python -m scripts.demo_pcam` | Première comparaison features / finetune / sidetune (ResNet-18) |
| `python -m scripts.demo_pcam_ablation --group all` | Ablation : taille du side, fusion, base |
| `python -m scripts.demo_pcam_optim` | Grille taille du side × nombre d'epochs |
| `python -m scripts.demo_pcam_benchmark` | 7 méthodes de transfert, 20k images |
| `python -m scripts.demo_pcam_final --seed 1 --eval_test` | Benchmark final adapter / finetune / sidetune, 50k images |
| `python -m scripts.eval_pcam --ckpt <fichiers .pth> --splits val test --out <json>` | Évaluer des checkpoints sans réentraîner |
| `python -m scripts.summarize_pcam --runs <dossiers> --out <json>` | Moyenne ± écart-type et tests de McNemar |
| `python scripts/generate_figures_v4.py` | Figures du rapport → `figures_v4/` |
| `python -m pytest tests -q` | Tests (données synthétiques, pas besoin de GPU) |

Options communes aux scripts `demo_pcam*` :
- `--seed` fixe les sous-ensembles d'images, le mélange et l'initialisation ;
- `--eval_test` évalue aussi sur le jeu de test ;
- `--save_ckpt` sauvegarde les poids ;
- `--train_subset`, `--val_subset` et `--test_subset` (0 = split complet) choisissent la taille des sous-ensembles.

Les sorties vont dans `scripts/results/<expérience>/seed<seed>/` : `results.json`, `log.txt` et les logs TensorBoard.

## Structure

```
pcam/                  code partagé : data.py (chargement), models.py (tous les modèles),
                       train.py (entraînement, évaluation, AUC), cli.py (arguments communs)
scripts/demo_pcam*.py  expériences ; eval_pcam.py, summarize_pcam.py, generate_figures*.py
scripts/results/       résultats JSON, logs, TensorBoard (checkpoints .pth non versionnés)
tests/                 tests pytest
figures*/              figures du rapport ; latex/ : sources du rapport ; docs/ : papier, rapport PDF
tlkit/ evkit/ tnt/ configs/   code d'origine du papier (non utilisé par les expériences PCam)
```

## Résultats (mars 2026)

Benchmark final : 50 000 images d'entraînement, 10 epochs, validation sur 2 000 images, un seul run.

| Méthode | Val acc | Paramètres entraînables |
|---|---|---|
| Adapters | 88,40 % | 507 k |
| Fine-tuning complet | 87,55 % | 23,5 M |
| Side-tuning | 85,60 % | 2,9 M |

Détails dans `scripts/results/` et le rapport (`RAPPORT_projet_...pdf`).

## Résultats multi-seeds et test (décembre 2026)

Mêmes réglages, 3 runs par méthode (mars + seeds 1 et 2), test complet (32 768 images).
Source : `scripts/results/final_summary.json` ; figures dans `figures_v4/`.

| Méthode | Val acc | Test acc | AUC test |
|---|---|---|---|
| Adapters | 87,5 ± 0,7 % | 83,6 ± 1,1 % | 0,929 ± 0,013 |
| Fine-tuning complet | 87,1 ± 1,0 % | 83,3 ± 1,7 % | 0,931 ± 0,013 |
| Side-tuning | 85,4 ± 1,1 % | 83,6 ± 0,9 % | 0,938 ± 0,002 |

Sur le test, les trois méthodes sont indistinguables : le test de McNemar donne des écarts significatifs à l'intérieur d'un run, mais leur sens change d'un seed à l'autre. Side-tuning est le plus stable. LoRA corrigé (seed 0, 20k images) : 87,4 % val, 83,2 % test, avec 638 k paramètres.

**Train complet** (262 144 images, 10 epochs, seed 0, un run ; `scripts/results/final_full/`) :

| Méthode | Val acc | Test acc | AUC test |
|---|---|---|---|
| Side-tuning | 89,40 % | 82,76 % | 0,927 |
| Adapters | 88,15 % | 82,82 % | 0,932 |
| Fine-tuning complet | 86,90 % | 82,55 % | 0,919 |

Side-tuning passe en tête en validation, mais sur le test les trois méthodes restent à égalité (McNemar, p > 0,1) et un peu sous les runs à 50k : plus de données ne réduit pas l'écart validation / test. Pour ce run, le train est lu à la volée depuis le h5 (`--lazy --num_workers 4`), car le charger en RAM demanderait 7,2 Go.

## Notes méthodologiques

- **Écarts non démontrés.** Les résultats de mars reposent sur un seul run, sans seed, évalué sur 2 000 images de validation (erreur-type d'environ ±0,75 point). Les écarts entre méthodes ne sont donc pas statistiquement établis. La version actuelle ajoute des seeds, l'évaluation sur le jeu de test complet (32 768 images) et des tests de McNemar ; ils confirment que le classement de mars ne tient pas sur le test.
- **LoRA.** La version de mars visait des couches `Linear` qui n'existent pas dans le ResNet-50 : son « LoRA » équivalait à « features ». LoRA s'applique désormais aux convolutions.
- **Mesures historiques.**
  - `val_loss` était divisé par la taille du batch ; c'est maintenant la vraie loss moyenne.
  - `train_acc` est cumulé sur toutes les epochs, comme avant ; `train_acc_last` donne celle de la dernière epoch.
- **BatchNorm de la base gelée.** La base gelée reste en mode `train()` pendant l'entraînement, comme en mars : ses statistiques BatchNorm s'adaptent à PCam.
