"""Interpretación de resultados: importancia de variables y figuras."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

sns.set_theme(style="whitegrid")


def importance_plot(model, features: list[str], out_path: Path) -> pd.DataFrame:
    imp = pd.Series(model.feature_importances_, index=features).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    imp.plot.barh(ax=ax, color="#2c7fb8")
    ax.set_title("Importancia de variables (Random Forest)")
    ax.set_xlabel("Importancia relativa")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return imp.sort_values(ascending=False)


def pred_vs_obs_plot(y_true, y_pred, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.7, color="#2c7fb8", edgecolor="white")
    lo = min(np.min(y_true), np.min(y_pred))
    hi = max(np.max(y_true), np.max(y_pred))
    ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="Ideal")
    ax.set_xlabel("Tasa de ocupación observada")
    ax.set_ylabel("Tasa de ocupación estimada")
    ax.set_title("Estimación vs observado (conjunto de prueba)")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def residuals_plot(y_true, y_pred, out_path: Path) -> None:
    resid = np.asarray(y_true) - np.asarray(y_pred)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(resid, bins=20, kde=True, ax=ax, color="#41b6c4")
    ax.axvline(0, color="red", ls="--", lw=1)
    ax.set_title("Distribución de residuos (observado − estimado)")
    ax.set_xlabel("Residuo")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
