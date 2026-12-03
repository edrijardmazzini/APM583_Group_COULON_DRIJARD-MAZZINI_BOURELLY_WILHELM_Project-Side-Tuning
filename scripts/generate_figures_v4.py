"""
generate_figures_v4.py  —  Figures du rapport, avec évaluation test et plusieurs seeds
=====================================================================================

À lancer depuis la racine du dépôt :
    python scripts/generate_figures_v4.py

Produit dans figures_v4/ :
    fig0 à fig5                 — mêmes figures que v3 (scripts/generate_figures_v3.py)
    fig6_final_seeds_bar.pdf    — val et test (moyenne ± écart-type sur les runs) par méthode
    fig7_params_vs_test.pdf     — paramètres entraînables vs accuracy test
    fig8_roc_test.pdf           — courbes ROC sur le jeu de test complet

Sources : scripts/results/final_summary.json (scripts/summarize_pcam.py) et les prédictions
test .npz (final_runs/seed*/preds/ ou final_test_preds/). Une figure dont les données
manquent est sautée avec un message.
"""

import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO_DIR)

from scripts import generate_figures_v3 as v3  # noqa: E402  (réutilise fig0..fig5, style et couleurs)

FIGURES_DIR = os.path.join(REPO_DIR, 'figures_v4')
RESULTS_DIR = os.path.join(REPO_DIR, 'scripts', 'results')
LABELS = {'adapter': 'Adapter', 'finetune': 'Fine-Tuning', 'sidetune': 'Side-Tuning'}


def _save(fig, name):
    path = os.path.join(FIGURES_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"    ✓ {path}")


def _load_summary():
    path = os.path.join(RESULTS_DIR, 'final_summary.json')
    if not os.path.exists(path):
        print(f"    ⚠ {path} absent — lancer scripts/summarize_pcam.py")
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def fig1_pcam_samples():
    """Comme v3, mais trouve les fichiers quelle que soit la convention de noms."""
    print("  [fig1] Exemples PCam...")
    try:
        import h5py
        from pcam.data import resolve_paths
        x_path, y_path = resolve_paths('train', os.path.join(REPO_DIR, 'data', 'pcam'))
        with h5py.File(x_path, 'r') as fx, h5py.File(y_path, 'r') as fy:
            imgs = np.asarray(fx[list(fx.keys())[0]][:500])
            labels = np.asarray(fy[list(fy.keys())[0]][:500]).reshape(-1)
    except Exception as e:  # données absentes : on garde la figure v3
        print(f"    ⚠ données PCam indisponibles ({e}) — figure sautée")
        return
    idx = list(np.where(labels == 0)[0][:4]) + list(np.where(labels == 1)[0][:4])
    fig, axes = plt.subplots(2, 4, figsize=(8, 4.2))
    for i, k in enumerate(idx):
        ax = axes[i // 4, i % 4]
        ax.imshow(imgs[k])
        ax.set_title('Tissu sain (label=0)' if i < 4 else 'Métastase (label=1)', fontsize=9,
                     color='#2e7d32' if i < 4 else '#c62828')
        ax.axis('off')
    fig.suptitle("Exemples d'images PatchCamelyon (96×96 px)", fontsize=12, fontweight='bold', y=1.01)
    fig.tight_layout()
    _save(fig, 'fig1_pcam_samples.png')


def fig6_final_seeds_bar():
    print("  [fig6] Benchmark final multi-seeds (val / test)...")
    summary = _load_summary()
    if not summary:
        return
    methods = [m for m in LABELS if m in summary['methods']]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    width = 0.38
    for j, (split, hatch) in enumerate([('val_acc', ''), ('test_acc', '//')]):
        means = [summary['methods'][m].get(split, {}).get('mean', np.nan) for m in methods]
        stds = [summary['methods'][m].get(split, {}).get('std', 0.0) for m in methods]
        xs = np.arange(len(methods)) + (j - 0.5) * width
        ax.bar(xs, means, width, yerr=stds, capsize=4, hatch=hatch, edgecolor='black', linewidth=0.6,
               color=[v3.COLORS[m] for m in methods], label='Validation' if j == 0 else 'Test')
        for x, mu, sd in zip(xs, means, stds):
            if not np.isnan(mu):
                ax.text(x, mu + sd + 0.3, f'{mu:.1f}', ha='center', va='bottom', fontsize=8)
    n_runs = {m: summary['methods'][m]['n_runs'] for m in methods}
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([f"{LABELS[m]}\n(n={n_runs[m]})" for m in methods])
    ax.set_ylabel('Accuracy (%)')
    lo = np.nanmin([summary['methods'][m][s]['mean'] for m in methods for s in ('val_acc', 'test_acc')
                    if s in summary['methods'][m]])
    ax.set_ylim(max(50, lo - 8), 100)
    ax.set_title('Benchmark final : moyenne ± écart-type sur les runs')
    ax.legend(frameon=False, loc='upper right')
    v3.clean(ax)
    fig.tight_layout()
    _save(fig, 'fig6_final_seeds_bar.pdf')


def fig7_params_vs_test():
    print("  [fig7] Paramètres vs accuracy test...")
    summary = _load_summary()
    if not summary:
        return
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for m, st in summary['methods'].items():
        if 'test_acc' not in st or 'n_params' not in st:
            continue
        x, y, e = st['n_params']['mean'], st['test_acc']['mean'], st['test_acc']['std']
        ax.errorbar(x, y, yerr=e, fmt='o', ms=9, capsize=4, color=v3.COLORS.get(m, 'k'),
                    markeredgecolor='black', label=LABELS.get(m, m))
        ax.annotate(LABELS.get(m, m), (x, y), textcoords='offset points', xytext=(8, 6), fontsize=9)
    ax.set_xscale('log')
    ax.set_xlabel('Paramètres entraînables (échelle log)')
    ax.set_ylabel('Accuracy test (%)')
    ax.set_title('Efficacité paramétrique (jeu de test complet)')
    v3.clean(ax)
    fig.tight_layout()
    _save(fig, 'fig7_params_vs_test.pdf')


def _roc_curve(labels, probs):
    order = np.argsort(-probs, kind='mergesort')
    y = labels[order].astype(bool)
    tpr = np.concatenate([[0], np.cumsum(y) / max(y.sum(), 1)])
    fpr = np.concatenate([[0], np.cumsum(~y) / max((~y).sum(), 1)])
    return fpr, tpr


def fig8_roc_test():
    print("  [fig8] Courbes ROC (test)...")
    from pcam.train import roc_auc
    seed_dirs = sorted(glob.glob(os.path.join(RESULTS_DIR, 'final_runs', 'seed*', 'preds')))
    preds_dir = seed_dirs[0] if seed_dirs else os.path.join(RESULTS_DIR, 'final_test_preds')
    files = {m: os.path.join(preds_dir, f'{m}_test.npz') for m in LABELS}
    files = {m: p for m, p in files.items() if os.path.exists(p)}
    if not files:
        print(f"    ⚠ aucune prédiction test dans {preds_dir}")
        return
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for m, path in files.items():
        d = np.load(path)
        fpr, tpr = _roc_curve(d['labels'], d['probs'])
        ax.plot(fpr, tpr, color=v3.COLORS[m], lw=1.8,
                label=f"{LABELS[m]} (AUC {roc_auc(d['labels'], d['probs']):.3f})")
    ax.plot([0, 1], [0, 1], ls='--', color='grey', lw=0.8)
    ax.set_xlabel('Taux de faux positifs')
    ax.set_ylabel('Taux de vrais positifs')
    ax.set_title(f"ROC sur le test ({os.path.basename(os.path.dirname(preds_dir))})")
    ax.legend(frameon=False, loc='lower right', fontsize=9)
    v3.clean(ax)
    fig.tight_layout()
    _save(fig, 'fig8_roc_test.pdf')


def use_corrected_lora():
    """Remplace dans v3.BENCHMARK (fig4, fig5) le LoRA de mars, qui n'adaptait aucune couche,
    par le LoRA sur convolutions de benchmark/seed0 (mêmes réglages : 20k, 10 epochs)."""
    path = os.path.join(RESULTS_DIR, 'benchmark', 'seed0', 'benchmark_results.json')
    if not os.path.exists(path):
        print(f"    ⚠ {path} absent — fig4/fig5 gardent l'ancien LoRA")
        return
    with open(path, encoding='utf-8') as f:
        lora = next((r for r in json.load(f) if r['method'] == 'lora'), None)
    if lora is None:
        return
    v3.BENCHMARK = [r for r in v3.BENCHMARK if r['method'].lower() != 'lora'] + [
        {'method': 'LoRA', 'val_acc': lora['val_acc'], 'train_acc': lora['train_acc'],
         'n_params': lora['n_params']}]
    v3.FIG5_LABEL_POS['LoRA'] = (0.12, 88.6, 'right')
    v3.FIG5_LABEL_POS['Adapter'] = (0.15, 85.6, 'right')  # sinon le label recouvre le point LoRA
    print(f"  ✓ LoRA corrigé : val {lora['val_acc']:.2f} %, {lora['n_params']:,} params")


if __name__ == '__main__':
    os.makedirs(FIGURES_DIR, exist_ok=True)
    v3.FIGURES_DIR = FIGURES_DIR  # les fonctions v3 écrivent dans figures_v4/
    use_corrected_lora()
    print(f"\nGénération des figures → {FIGURES_DIR}\n")
    v3.fig0_icifar()
    fig1_pcam_samples()
    v3.fig2_baseline_datasize()
    v3.fig3_ablation_heatmap()
    v3.fig4_benchmark_bar()
    v3.fig5_scatter_params()
    fig6_final_seeds_bar()
    fig7_params_vs_test()
    fig8_roc_test()
    print(f"\n✅ Figures dans {FIGURES_DIR}/")
