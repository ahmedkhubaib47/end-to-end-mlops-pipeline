"""Result figures (SVG) generated from actual pipeline outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from .metrics import calibration_table  # noqa: E402


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)
    return path


def roc_pr_figure(y_true, prob, path: Path, *, title: str) -> Path:
    fpr, tpr, _ = roc_curve(y_true, prob)
    precision, recall, _ = precision_recall_curve(y_true, prob)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    axes[0].plot(fpr, tpr, lw=1.8)
    axes[0].plot([0, 1], [0, 1], ls="--", lw=1, color="gray")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve")
    axes[1].plot(recall, precision, lw=1.8)
    axes[1].axhline(float(np.mean(y_true)), ls="--", lw=1, color="gray",
                    label="prevalence")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curve")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=10)
    return _save(fig, path)


def calibration_figure(y_true, prob, path: Path, *, title: str) -> Path:
    table = calibration_table(y_true, prob)
    predicted = [r["mean_predicted"] for r in table]
    observed = [r["observed_rate"] for r in table]
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.plot([0, max(predicted + observed)], [0, max(predicted + observed)],
            ls="--", lw=1, color="gray", label="perfect calibration")
    ax.plot(predicted, observed, marker="o", lw=1.8)
    ax.set_xlabel("Mean predicted probability (decile bins)")
    ax.set_ylabel("Observed default rate")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)


def drift_figure(real_drift: list[dict], simulated_drift: list[dict],
                 path: Path, *, top_n: int = 10) -> Path:
    """PSI bars: real test split vs simulated shift (labeled)."""
    simulated = {r["feature"]: r["psi"] for r in simulated_drift}
    rows = sorted(real_drift, key=lambda r: simulated.get(r["feature"], 0),
                  reverse=True)[:top_n]
    features = [r["feature"] for r in rows][::-1]
    real_psi = [r["psi"] for r in rows][::-1]
    sim_psi = [simulated.get(f, 0.0) for f in features]
    y = np.arange(len(features))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(y - 0.2, real_psi, height=0.4, label="test split (real rows)")
    ax.barh(y + 0.2, sim_psi, height=0.4,
            label="simulated shift (perturbed test rows)")
    ax.axvline(0.10, ls="--", lw=1, color="gray")
    ax.axvline(0.25, ls=":", lw=1, color="gray")
    ax.text(0.10, len(features) - 0.3, " moderate", fontsize=7, color="gray")
    ax.text(0.25, len(features) - 0.3, " large", fontsize=7, color="gray")
    ax.set_yticks(y, features, fontsize=8)
    ax.set_xlabel("Population stability index vs training split")
    ax.set_title("Feature drift (PSI): real split vs simulated shift",
                 fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)


def latency_figure(latencies_ms: list[float], path: Path, *,
                   title: str) -> Path:
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.hist(latencies_ms, bins=30, edgecolor="white", lw=0.4)
    for q, style in ((50, "-"), (95, "--"), (99, ":")):
        value = float(np.quantile(latencies_ms, q / 100))
        ax.axvline(value, ls=style, lw=1.2, label=f"p{q} = {value:.1f} ms")
    ax.set_xlabel("Request latency (ms, local benchmark)")
    ax.set_ylabel("Requests")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)
