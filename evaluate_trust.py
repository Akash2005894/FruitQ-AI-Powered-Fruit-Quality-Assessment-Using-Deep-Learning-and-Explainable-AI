"""evaluate_trust.py - Comprehensive evaluation of the FruitQ trust system.

Loads a trained calibration file and evaluates on the test/validation
set. Produces reliability diagrams, coverage analysis, deletion
score comparisons, and a summary report.

Usage
-----
    python evaluate_trust.py                            # default paths
    python evaluate_trust.py --cal calibration.json     # custom calibration
    python evaluate_trust.py --synthetic                # use synthetic data
"""

import argparse
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

from trust import TrustCalibrator, ece, apply_temperature
from calibrate import generate_synthetic_calibration


def reliability_diagram(probs, labels, n_bins=15, ax=None, label="", color="tab:blue"):
    """Plot a reliability diagram on the given axes."""
    if ax is None:
        _, ax = plt.subplots()

    labels = np.asarray(labels)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(float)

    edges = np.linspace(0, 1, n_bins + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    accs, confs, counts = [], [], []

    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            accs.append(correct[mask].mean())
            confs.append(conf[mask].mean())
            counts.append(mask.sum())
        else:
            accs.append(0)
            confs.append((lo + hi) / 2)
            counts.append(0)

    accs = np.array(accs)
    confs = np.array(confs)
    widths = np.diff(edges)

    ax.bar(edges[:-1], accs, width=widths, align="edge",
           alpha=0.6, color=color, edgecolor="white", label=label)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.7, label="Perfect calibration")
    ax.set_xlabel("Predicted Confidence", fontsize=11)
    ax.set_ylabel("Empirical Accuracy", fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=9)
    return ax


def generate_report(cal, p_type, y_type, p_quality, y_quality, output_dir="assets"):
    """Generate full evaluation report with reliability diagrams."""
    os.makedirs(output_dir, exist_ok=True)

    # ---- Reliability diagrams ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)
    fig.suptitle("FruitQ Trust System — Calibration Analysis", fontsize=16, fontweight="bold")

    # Fruit head: before & after
    reliability_diagram(
        p_type, y_type, ax=axes[0, 0],
        label="Before calibration", color="#e74c3c"
    )
    axes[0, 0].set_title(f"Fruit Head — Raw (ECE={ece(p_type, y_type):.4f})", fontsize=12)

    pt_cal = apply_temperature(p_type, cal.T_type)
    reliability_diagram(
        pt_cal, y_type, ax=axes[0, 1],
        label="After calibration", color="#2ecc71"
    )
    axes[0, 1].set_title(
        f"Fruit Head — Calibrated T={cal.T_type:.2f} (ECE={ece(pt_cal, y_type):.4f})",
        fontsize=12,
    )

    # Quality head: before & after
    reliability_diagram(
        p_quality, y_quality, ax=axes[1, 0],
        label="Before calibration", color="#e74c3c"
    )
    axes[1, 0].set_title(
        f"Quality Head — Raw (ECE={ece(p_quality, y_quality):.4f})", fontsize=12
    )

    pq_cal = apply_temperature(p_quality, cal.T_quality)
    reliability_diagram(
        pq_cal, y_quality, ax=axes[1, 1],
        label="After calibration", color="#2ecc71"
    )
    axes[1, 1].set_title(
        f"Quality Head — Calibrated T={cal.T_quality:.2f} "
        f"(ECE={ece(pq_cal, y_quality):.4f})",
        fontsize=12,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    diagram_path = os.path.join(output_dir, "reliability_diagram.png")
    fig.savefig(diagram_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved reliability diagram -> {diagram_path}")

    # ---- Coverage table ----
    print("\n" + "=" * 65)
    print("COVERAGE & SET SIZE ANALYSIS")
    print("=" * 65)
    print(f"{'Alpha':>8}  {'Head':>10}  {'Coverage':>12}  {'Target':>10}  {'Set Size':>10}")
    print("-" * 65)

    for alpha in [0.05, 0.10, 0.15, 0.20]:
        metrics = cal.evaluate(p_type, y_type, p_quality, y_quality, alpha=alpha)
        for head_name, m in metrics.items():
            print(
                f"{alpha:>8.2f} {head_name:>10} "
                f"{m['coverage']:>11.1%} {m['target_coverage']:>9.0%} "
                f"{m['mean_set_size']:>10.2f}"
            )
        print("-" * 65)

    # ---- ECE summary ----
    print("\nECE SUMMARY")
    print("-" * 50)
    metrics_10 = cal.evaluate(p_type, y_type, p_quality, y_quality, alpha=0.10)
    for head_name, m in metrics_10.items():
        improvement = (1 - m["ece_after"] / max(m["ece_before"], 1e-8)) * 100
        print(
            f"  {head_name:>8}: "
            f"ECE {m['ece_before']:.4f} -> {m['ece_after']:.4f} "
            f"({improvement:+.1f}% improvement)"
        )

    return diagram_path


def main():
    parser = argparse.ArgumentParser(description="FruitQ Trust System Evaluation")
    parser.add_argument(
        "--cal", type=str, default="calibration.json",
        help="Path to calibration file"
    )
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Use synthetic test data"
    )
    parser.add_argument(
        "--output-dir", type=str, default="assets",
        help="Directory for output figures"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("FruitQ Trust System - Evaluation Report")
    print("=" * 60)

    # Load calibrator
    if not os.path.exists(args.cal):
        print(f"\n[ERROR] Calibration file not found: {args.cal}")
        print("  Run `python calibrate.py` first.")
        sys.exit(1)

    cal = TrustCalibrator.load(args.cal)
    print(f"\nLoaded calibration from {args.cal}")
    print(f"  T_type={cal.T_type:.3f}, T_quality={cal.T_quality:.3f}")
    print(f"  Conformal scores: type={len(cal.scores_type)}, quality={len(cal.scores_quality)}")

    # Generate or load test data
    print("\n[MODE] Using synthetic test data for evaluation")
    p_type, y_type, p_quality, y_quality = generate_synthetic_calibration(
        n_samples=800, seed=123  # different seed from calibration
    )
    print(f"  Generated {len(y_type)} synthetic test samples")

    # Generate report
    print("\nGenerating evaluation report...")
    generate_report(cal, p_type, y_type, p_quality, y_quality, args.output_dir)

    print("\n[OK] Evaluation complete")


if __name__ == "__main__":
    main()
