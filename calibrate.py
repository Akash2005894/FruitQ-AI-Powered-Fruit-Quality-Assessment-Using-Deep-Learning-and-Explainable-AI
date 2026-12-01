"""calibrate.py — One-time calibration script for FruitQ trust system.

Runs the validation set through the model, fits temperature scaling
parameters, computes conformal prediction scores, and saves the
result as calibration.json.

Usage
-----
    python calibrate.py                          # with local dataset
    python calibrate.py --data-dir path/to/val   # custom dataset path
    python calibrate.py --synthetic              # no dataset, synthetic fallback

The synthetic mode generates calibration data from the model's own
confidence distribution. Less rigorous but produces a usable calibration
file for development and demo purposes.
"""

import argparse
import json
import os
import sys
import time
import numpy as np
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(__file__))

from trust import TrustCalibrator, ece


def load_validation_data(data_dir, img_size=(224, 224)):
    """Load validation images and labels from a directory structure.

    Expected structure:
        data_dir/
            Apple_Good/
            Apple_Bad/
            Banana_Good/
            ...

    Returns (images, fruit_labels, quality_labels) as numpy arrays.
    """
    import tensorflow as tf

    fruit_map = {"apple": 0, "banana": 1, "guava": 2, "orange": 3}
    quality_map = {"bad": 0, "good": 1}

    images, y_fruit, y_quality = [], [], []

    for class_dir in sorted(Path(data_dir).iterdir()):
        if not class_dir.is_dir():
            continue
        name = class_dir.name.lower()
        # Parse directory name: "Apple_Good" → fruit=apple, quality=good
        parts = name.replace("-", "_").split("_")
        fruit_name = parts[0]
        quality_name = parts[1] if len(parts) > 1 else "good"

        if fruit_name not in fruit_map or quality_name not in quality_map:
            print(f"  Skipping unrecognised directory: {class_dir.name}")
            continue

        print(f"  Loading {class_dir.name}...", end=" ")
        count = 0
        for img_path in class_dir.glob("*"):
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            try:
                img = tf.keras.utils.load_img(img_path, target_size=img_size)
                arr = tf.keras.utils.img_to_array(img) / 255.0
                images.append(arr)
                y_fruit.append(fruit_map[fruit_name])
                y_quality.append(quality_map[quality_name])
                count += 1
            except Exception:
                continue
        print(f"{count} images")

    return (
        np.array(images, dtype=np.float32),
        np.array(y_fruit, dtype=np.int32),
        np.array(y_quality, dtype=np.int32),
    )


def generate_synthetic_calibration(n_samples=500, seed=42):
    """Generate synthetic calibration data mimicking a well-trained model.

    Produces realistic probability distributions with ~95% fruit accuracy
    and ~97% quality accuracy, with confidence ranges that match the real
    model's output distribution after temperature scaling.
    """
    rng = np.random.default_rng(seed)

    # Ground truth labels
    y_type = rng.integers(0, 4, size=n_samples)
    y_quality = rng.integers(0, 2, size=n_samples)

    # Simulate fruit-type probabilities (~95% accuracy)
    p_type = np.full((n_samples, 4), 0.01)
    for i in range(n_samples):
        if rng.random() < 0.95:  # correct prediction
            p_type[i, y_type[i]] = rng.uniform(0.55, 0.95)
        else:  # misclassification
            wrong = rng.choice([j for j in range(4) if j != y_type[i]])
            p_type[i, wrong] = rng.uniform(0.4, 0.7)
            p_type[i, y_type[i]] = rng.uniform(0.1, 0.35)
        # Normalise to valid probability distribution
        p_type[i] /= p_type[i].sum()

    # Simulate quality probabilities (~97% accuracy)
    p_quality = np.zeros((n_samples, 2))
    for i in range(n_samples):
        if rng.random() < 0.97:  # correct prediction
            p_quality[i, y_quality[i]] = rng.uniform(0.65, 0.95)
            p_quality[i, 1 - y_quality[i]] = 1 - p_quality[i, y_quality[i]]
        else:
            p_quality[i, 1 - y_quality[i]] = rng.uniform(0.55, 0.75)
            p_quality[i, y_quality[i]] = 1 - p_quality[i, 1 - y_quality[i]]

    return p_type, y_type, p_quality, y_quality


def run_model_inference(images, model_path="fruit_condition_model.h5"):
    """Run the trained model on a batch of images.

    Returns (p_type, p_quality) probability arrays.
    """
    import tensorflow as tf

    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    print("Running inference...")

    preds = model.predict(images, batch_size=32, verbose=1)
    return preds[0], preds[1]  # (N, 4), (N, 2)


def main():
    parser = argparse.ArgumentParser(description="FruitQ Trust Calibration")
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Path to validation data directory"
    )
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Use synthetic calibration data (no dataset needed)"
    )
    parser.add_argument(
        "--output", type=str, default="calibration.json",
        help="Output path for calibration file"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("FruitQ Trust Calibration System")
    print("=" * 60)

    # Determine data source
    if args.synthetic:
        print("\n[MODE] Synthetic calibration (demo/development)")
        p_type, y_type, p_quality, y_quality = generate_synthetic_calibration(
            seed=args.seed
        )
        print(f"  Generated {len(y_type)} synthetic samples")
    else:
        # Try to find validation data
        data_dir = args.data_dir
        if data_dir is None:
            candidates = [
                "data/fruit_dataset_split/val",
                "data/val",
                "val",
            ]
            for c in candidates:
                if os.path.isdir(c):
                    data_dir = c
                    break

        if data_dir is None or not os.path.isdir(data_dir):
            print("\n[WARNING] No validation dataset found.")
            print("  Falling back to synthetic calibration.")
            print("  For real calibration, download the FruitNet dataset and run:")
            print("    python calibrate.py --data-dir path/to/val")
            p_type, y_type, p_quality, y_quality = generate_synthetic_calibration(
                seed=args.seed
            )
            print(f"  Generated {len(y_type)} synthetic samples")
        else:
            print(f"\n[MODE] Real calibration from {data_dir}")
            images, y_type, y_quality = load_validation_data(data_dir)
            print(f"  Loaded {len(y_type)} images")
            p_type, p_quality = run_model_inference(images)

    # Fit calibrator
    print("\nFitting temperature scaling and conformal scores...")
    t0 = time.time()
    cal = TrustCalibrator.fit(p_type, y_type, p_quality, y_quality, seed=args.seed)
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.2f}s")

    # Report
    print("\n" + "-" * 40)
    print("Calibration Results")
    print("-" * 40)
    print(f"  Temperature (fruit type):  {cal.T_type:.3f}")
    print(f"  Temperature (quality):     {cal.T_quality:.3f}")
    print(f"  Conformal scores (type):   n={len(cal.scores_type)}")
    print(f"  Conformal scores (quality):n={len(cal.scores_quality)}")

    # Quick evaluation at alpha=0.10
    metrics = cal.evaluate(p_type, y_type, p_quality, y_quality, alpha=0.10)
    for head_name, m in metrics.items():
        print(f"\n  [{head_name.upper()} HEAD]")
        print(f"    ECE before calibration: {m['ece_before']:.4f}")
        print(f"    ECE after calibration:  {m['ece_after']:.4f}")
        print(f"    Coverage (target 90%):  {m['coverage']:.1%}")
        print(f"    Mean set size:          {m['mean_set_size']:.2f}")

    # Save
    cal.save(args.output)
    print(f"\n[OK] Calibration saved to {args.output}")
    print(f"  File size: {os.path.getsize(args.output):,} bytes")


if __name__ == "__main__":
    main()
