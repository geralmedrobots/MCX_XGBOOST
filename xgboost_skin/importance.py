"""
Feature importance analysis for the xgboost_skin MultiOutputRegressor models.

Usage:
    python -m xgboost_skin.importance                         # uses default model
    python -m xgboost_skin.importance --model model/shot_noise.joblib
"""

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

# ── Constants ────────────────────────────────────────────────────────────────
WAVELENGTHS = [660, 730, 810, 850, 930, 970]
STAT_NAMES = ["mean", "std", "min", "max", "p10", "p50", "p90"]
TARGET_NAMES = ["StO2", "cHb", "ublood", "mel", "pblood", "w1", "w2", "w3", "w4", "w5"]

DEFAULT_MODEL = Path(__file__).parent / "model" / "qe_and_shot.joblib"


def build_feature_names() -> list[str]:
    """Return human-readable feature names matching extract_features order."""
    names = []
    # Per-channel stats: 7 stats × 6 channels = 42
    for wl in WAVELENGTHS:
        for stat in STAT_NAMES:
            names.append(f"{wl}nm_{stat}")
    # Cross-channel ratios & differences: 15 pairs × 2 = 30
    for i in range(6):
        for j in range(i + 1, 6):
            names.append(f"ratio_{WAVELENGTHS[i]}/{WAVELENGTHS[j]}")
            names.append(f"diff_{WAVELENGTHS[i]}-{WAVELENGTHS[j]}")
    return names


def get_importances(model) -> np.ndarray:
    """
    Extract feature importance matrix from a MultiOutputRegressor.
    Returns shape (n_targets, n_features).
    """
    return np.array([est.feature_importances_ for est in model.estimators_])


def plot_per_target(importances: np.ndarray, feature_names: list[str], top_k: int = 15):
    """One horizontal bar chart per target showing top-k features."""
    n_targets = importances.shape[0]
    cols = 2
    rows = (n_targets + 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    axes = axes.ravel()

    for idx in range(n_targets):
        ax = axes[idx]
        imp = importances[idx]
        order = np.argsort(imp)[-top_k:]
        ax.barh([feature_names[i] for i in order], imp[order])
        ax.set_title(f"{TARGET_NAMES[idx]}")
        ax.set_xlabel("Importance (gain)")

    for idx in range(n_targets, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(f"Top-{top_k} Feature Importances per Target", fontsize=14, y=1.01)
    fig.tight_layout()
    return fig


def plot_aggregated(importances: np.ndarray, feature_names: list[str]):
    """Single bar chart with mean importance across all targets."""
    mean_imp = importances.mean(axis=0)
    order = np.argsort(mean_imp)
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.barh([feature_names[i] for i in order], mean_imp[order])
    ax.set_title("Mean Feature Importance Across All Targets")
    ax.set_xlabel("Mean importance (gain)")
    fig.tight_layout()
    return fig


def plot_heatmap(importances: np.ndarray, feature_names: list[str]):
    """Heatmap: targets × features."""
    fig, ax = plt.subplots(figsize=(18, 6))
    im = ax.imshow(importances, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(len(TARGET_NAMES)), TARGET_NAMES)
    ax.set_xticks(range(len(feature_names)), feature_names, rotation=90, fontsize=6)
    ax.set_title("Feature Importance Heatmap (targets × features)")
    fig.colorbar(im, ax=ax, label="Importance (gain)")
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description="Feature importance for xgboost_skin models")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL), help="Path to .joblib model")
    parser.add_argument("--top-k", type=int, default=15, help="Number of top features per target")
    parser.add_argument("--save", action="store_true", help="Save figures to xgboost_skin/figures/")
    args = parser.parse_args()

    model = joblib.load(args.model)
    feature_names = build_feature_names()
    importances = get_importances(model)

    print(f"Model: {args.model}")
    print(f"Features: {importances.shape[1]}, Targets: {importances.shape[0]}")
    print()

    # Print top features per target
    for idx, target in enumerate(TARGET_NAMES):
        order = np.argsort(importances[idx])[::-1][:args.top_k]
        print(f"── {target} ──")
        for rank, fi in enumerate(order, 1):
            print(f"  {rank:>2}. {feature_names[fi]:<25s} {importances[idx, fi]:.4f}")
        print()

    fig1 = plot_per_target(importances, feature_names, top_k=args.top_k)
    fig2 = plot_aggregated(importances, feature_names)
    fig3 = plot_heatmap(importances, feature_names)

    if args.save:
        out_dir = Path(__file__).parent / "figures"
        out_dir.mkdir(exist_ok=True)
        fig1.savefig(out_dir / "importance_per_target.png", dpi=150, bbox_inches="tight")
        fig2.savefig(out_dir / "importance_aggregated.png", dpi=150, bbox_inches="tight")
        fig3.savefig(out_dir / "importance_heatmap.png", dpi=150, bbox_inches="tight")
        print(f"Figures saved to {out_dir}")

    plt.show()


if __name__ == "__main__":
    main()
