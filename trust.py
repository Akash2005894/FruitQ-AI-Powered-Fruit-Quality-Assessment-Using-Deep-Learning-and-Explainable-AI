"""trust.py — Calibration, conformal prediction, and explanation checks for FruitQ.

Works on numpy arrays only (no TensorFlow import), so it can be unit-tested
and reused by Streamlit now and FastAPI later.

Head conventions (adapted for the actual FruitQ model):
  * fruit-type head : softmax probs, shape (N, K)   — K=4 classes
  * quality head    : softmax probs, shape (N, 2)    — 2 classes [Bad, Good]

Both heads are treated uniformly as multi-class softmax outputs.
"""

import json
import math
import numpy as np

EPS = 1e-7


# ------------------------------------------------------------------ basics
def _logits(probs):
    """Convert probabilities back to logits for temperature scaling."""
    return np.log(np.clip(probs, EPS, 1.0))


def _softmax(z, T=1.0):
    """Apply softmax with temperature T to logit array z."""
    z = z / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def apply_temperature(probs, T):
    """Re-calibrate probability vector with temperature scaling."""
    return _softmax(_logits(probs), T)


# ----------------------------------------------------------- calibration
def fit_temperature(probs, labels):
    """Grid-search the temperature that minimises NLL on held-out data.

    Parameters
    ----------
    probs : ndarray (N, K)
        Softmax probability matrix from the model.
    labels : ndarray (N,)
        Integer ground-truth labels.

    Returns
    -------
    float
        Optimal temperature T*.
    """
    logits = _logits(probs)
    labels = np.asarray(labels)
    idx = np.arange(len(labels))
    best_T, best_nll = 1.0, np.inf
    for T in np.linspace(0.3, 5.0, 236):
        p = _softmax(logits, T)
        nll = -np.mean(np.log(np.clip(p[idx, labels], EPS, 1.0)))
        if nll < best_nll:
            best_T, best_nll = float(T), nll
    return best_T


def ece(probs, labels, n_bins=15):
    """Expected Calibration Error with uniform binning.

    Parameters
    ----------
    probs : ndarray (N, K)
    labels : ndarray (N,)
    n_bins : int

    Returns
    -------
    float
        Scalar ECE value in [0, 1].
    """
    labels = np.asarray(labels)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


# ------------------------------------------------- split conformal (LAC)
def conformity_scores(probs, labels):
    """Non-conformity score: 1 - p(true class)."""
    return 1.0 - probs[np.arange(len(labels)), np.asarray(labels)]


def conformal_threshold(scores, alpha):
    """Finite-sample valid quantile for coverage guarantee 1-alpha.

    Returns inf when the calibration set is too small for the
    requested alpha level.
    """
    s = np.sort(np.asarray(scores))
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if k > n else float(s[k - 1])


def prediction_set(probs_row, qhat):
    """Construct the prediction set for a single sample.

    Parameters
    ----------
    probs_row : ndarray (K,)
        Calibrated probability vector for one sample.
    qhat : float
        Conformal threshold from conformal_threshold().

    Returns
    -------
    list[int]
        Indices of classes included in the prediction set.
    """
    if math.isinf(qhat):
        return list(range(len(probs_row)))
    return [int(i) for i in np.where(probs_row >= 1.0 - qhat)[0]]


# ------------------------------------------------- deletion faithfulness
def deletion_score(predict_fn, image, cam, class_idx, steps=10, fill=0.5):
    """Measure explanation faithfulness via progressive pixel deletion.

    Progressively erases the most CAM-salient pixels and tracks
    the class probability drop. LOW AUC = faithful explanation.

    Parameters
    ----------
    predict_fn : callable
        (N, H, W, 3) float32 batch → (N, K) probability matrix.
    image : ndarray (H, W, 3)
        Input image normalised to [0, 1].
    cam : ndarray (H, W)
        Grad-CAM heatmap.
    class_idx : int
        Predicted class index to track.
    steps : int
        Number of deletion fractions.
    fill : float
        Fill value for erased pixels (mean pixel intensity).

    Returns
    -------
    tuple[float, ndarray]
        (AUC, probability curve). Low AUC means the heatmap
        is faithful — erasing highlighted regions hurts the prediction.
    """
    h, w = cam.shape
    order = np.argsort(-cam.reshape(-1))
    batch = []
    for f in np.linspace(0.0, 1.0, steps + 1):
        img = image.copy().reshape(-1, 3)
        img[order[: int(f * h * w)]] = fill
        batch.append(img.reshape(h, w, 3))
    curve = np.asarray(predict_fn(np.stack(batch)))[:, class_idx]
    curve = curve / max(curve[0], EPS)
    auc = float(np.sum((curve[1:] + curve[:-1]) / 2.0) / steps)
    return auc, curve


# --------------------------------------------------------------- calibrator
class TrustCalibrator:
    """Holds temperature parameters and conformal scores.

    Alpha (confidence level) can be changed at runtime without
    re-fitting, because the raw conformal scores are stored.
    """

    def __init__(self, T_type, T_quality, scores_type, scores_quality, meta=None):
        self.T_type = T_type
        self.T_quality = T_quality
        self.scores_type = np.asarray(scores_type)
        self.scores_quality = np.asarray(scores_quality)
        self.meta = meta or {}

    # ----------------------------------------------------------- fitting
    @classmethod
    def fit(cls, p_type, y_type, p_quality, y_quality, seed=0):
        """Fit temperatures and compute conformal scores on the VALIDATION set.

        The validation set is split 50/50:
          - First half  → temperature fitting (minimise NLL)
          - Second half → conformal score computation

        This ensures the conformal coverage guarantee is not
        invalidated by temperature tuning on the same data.

        Parameters
        ----------
        p_type : ndarray (N, K)
            Raw softmax probs from the fruit-type head.
        y_type : ndarray (N,)
            Integer labels for fruit type.
        p_quality : ndarray (N, 2)
            Raw softmax probs from the quality head.
        y_quality : ndarray (N,)
            Integer labels for quality (0=Bad, 1=Good).
        seed : int
            Random seed for reproducible split.
        """
        y_type = np.asarray(y_type)
        y_quality = np.asarray(y_quality)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(y_type))
        a, b = perm[: len(perm) // 2], perm[len(perm) // 2 :]

        # Fit temperatures on first half
        T_t = fit_temperature(p_type[a], y_type[a])
        T_q = fit_temperature(p_quality[a], y_quality[a])

        # Compute conformal scores on second half
        s_t = conformity_scores(apply_temperature(p_type[b], T_t), y_type[b])
        s_q = conformity_scores(apply_temperature(p_quality[b], T_q), y_quality[b])

        meta = {
            "n_fit": int(len(a)),
            "n_cal": int(len(b)),
            "seed": seed,
            "T_type": float(T_t),
            "T_quality": float(T_q),
        }
        return cls(T_t, T_q, s_t, s_q, meta)

    # --------------------------------------------------------- inference
    def assess(self, p_type, p_quality, alpha=0.1,
               type_names=None, quality_names=("Bad", "Good")):
        """Assess a single image prediction with calibrated trust.

        Parameters
        ----------
        p_type : array-like (K,)
            Raw softmax probs from the fruit-type head.
        p_quality : array-like (2,)
            Raw softmax probs from the quality head.
        alpha : float
            Significance level (0.05 for 95% coverage, 0.10 for 90%).

        Returns
        -------
        dict
            Calibrated prediction, prediction sets, and trust status.
        """
        # Apply temperature scaling
        pt = apply_temperature(
            np.asarray(p_type, dtype=np.float64).reshape(1, -1), self.T_type
        )[0]
        pq = apply_temperature(
            np.asarray(p_quality, dtype=np.float64).reshape(1, -1), self.T_quality
        )[0]

        # Compute conformal prediction sets
        st = prediction_set(pt, conformal_threshold(self.scores_type, alpha))
        sq = prediction_set(pq, conformal_threshold(self.scores_quality, alpha))

        # Determine trust status
        K = len(pt)
        tn = type_names or [str(i) for i in range(K)]

        if len(st) == 0 or len(st) == K:
            status = "unsupported"
        elif len(st) > 1 or len(sq) != 1:
            status = "review"
        else:
            status = "accepted"

        return {
            "fruit": tn[int(pt.argmax())],
            "fruit_conf": float(pt.max()),
            "fruit_set": [tn[i] for i in st],
            "quality": quality_names[int(pq.argmax())],
            "quality_conf": float(pq.max()),
            "quality_set": [quality_names[i] for i in sq],
            "status": status,
            "alpha": alpha,
            "probs_type": pt.tolist(),
            "probs_quality": pq.tolist(),
        }

    # ------------------------------------------------------- evaluation
    def evaluate(self, p_type, y_type, p_quality, y_quality, alpha=0.1):
        """Evaluate calibration quality on a TEST set.

        Returns ECE before/after temperature scaling, empirical
        coverage, and mean prediction set size for each head.
        """
        y_type = np.asarray(y_type)
        y_quality = np.asarray(y_quality)
        out = {}
        for name, p, y, T, sc in (
            ("type", p_type, y_type, self.T_type, self.scores_type),
            ("quality", p_quality, y_quality, self.T_quality, self.scores_quality),
        ):
            pc = apply_temperature(p, T)
            q = conformal_threshold(sc, alpha)
            sets = [prediction_set(r, q) for r in pc]
            out[name] = {
                "ece_before": ece(p, y),
                "ece_after": ece(pc, y),
                "coverage": float(np.mean([y[i] in s for i, s in enumerate(sets)])),
                "mean_set_size": float(np.mean([len(s) for s in sets])),
                "target_coverage": 1 - alpha,
            }
        return out

    # -------------------------------------------------------- persistence
    def save(self, path):
        """Serialize calibrator state to JSON."""
        with open(path, "w") as f:
            json.dump(
                {
                    "T_type": self.T_type,
                    "T_quality": self.T_quality,
                    "scores_type": self.scores_type.tolist(),
                    "scores_quality": self.scores_quality.tolist(),
                    "meta": self.meta,
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, path):
        """Load calibrator from a JSON file."""
        with open(path) as f:
            d = json.load(f)
        return cls(
            d["T_type"],
            d["T_quality"],
            d["scores_type"],
            d["scores_quality"],
            d.get("meta"),
        )
