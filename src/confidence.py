"""Confidence c = sigmoid(b + theta . f) from the OCR string ALONE (eq. 3), Brier fit, ECE (eq. 4)."""
import re
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from textproc import HASANTA, BN_DIGITS

FEATURES = ["f1_non_bangla", "f2_bad_hasanta", "f3_in_wordlist", "f4_rel_len",
            "f5_longest_run", "f6_digit_letter_mix"]
BN_LETTER = re.compile(r"[\u0985-\u09B9\u09CE\u09DC-\u09DF]")


def build_wordlist(gt_series, exclude_counter=None):
    """Word list = set of train GROUND-TRUTH tokens (>=2 code points). A set, not a parameter."""
    c = Counter()
    for s in gt_series:
        c.update(t for t in s.split(" ") if len(t) >= 2)
    return c


def features(ocr, wordset, median_len):
    """Algorithm 3. Only the normalized OCR string is used (never gt)."""
    s = ocr
    nospace = [ch for ch in s if ch != " "]
    n = len(nospace)
    f1 = sum(1 for ch in nospace if not ("\u0980" <= ch <= "\u09ff")) / n if n else 0.0
    # f2: hasanta that ends string / is followed by space, digit or another hasanta
    tot = bad = 0
    for i, ch in enumerate(s):
        if ch == HASANTA:
            tot += 1
            nxt = s[i + 1] if i + 1 < len(s) else None
            if nxt is None or nxt == " " or nxt == HASANTA or nxt.isdigit() or nxt in BN_DIGITS:
                bad += 1
    f2 = bad / tot if tot else 0.0
    toks = [t for t in s.split(" ") if len(t) >= 2]
    f3 = sum(1 for t in toks if t in wordset) / len(toks) if toks else 1.0
    f4 = min(3.0, max(0.0, len(s) / median_len)) if median_len > 0 else 0.0
    if s:
        longest = cur = 1
        for a, b in zip(s, s[1:]):
            cur = cur + 1 if a == b else 1
            longest = max(longest, cur)
        f5 = longest / len(s)
    else:
        f5 = 0.0
    alltoks = [t for t in s.split(" ") if t]
    mix = sum(1 for t in alltoks if any(c in BN_DIGITS for c in t) and BLN(t))
    f6 = mix / len(alltoks) if alltoks else 0.0
    return [f1, f2, f3, f4, f5, f6]


def BLN(t):
    return bool(BN_LETTER.search(t))


def sigmoid(t):
    return 1.0 / (1.0 + np.exp(-np.clip(t, -35, 35)))


def predict(X, params):
    """params = [b, theta_1..theta_m]; X is (N, m)."""
    return sigmoid(params[0] + X @ params[1:])


def brier(c, y):
    return float(np.mean((np.asarray(c) - np.asarray(y)) ** 2))


def fit_confidence(X, y, seeds=5):
    """Minimize mean Brier on train. No standardization (it would add parameters)."""
    m = X.shape[1]
    obj = lambda p: brier(predict(X, p), y)
    rng = np.random.default_rng(0)
    best = None
    for k in range(seeds):
        p0 = np.zeros(m + 1) if k == 0 else rng.normal(0, 0.5, m + 1)
        r = minimize(obj, p0, method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def ece(c, y, n_bins=10):
    """Eq. (4): ten bins of nearly equal size (sorted by confidence)."""
    c, y = np.asarray(c, float), np.asarray(y, float)
    order = np.argsort(c, kind="stable")
    c, y = c[order], y[order]
    N = len(c)
    total, bins = 0.0, []
    for idx in np.array_split(np.arange(N), n_bins):
        if len(idx) == 0:
            continue
        cb, yb = c[idx].mean(), y[idx].mean()
        total += len(idx) / N * abs(cb - yb)
        bins.append((float(cb), float(yb), int(len(idx))))
    return float(total), bins


def plot_calibration(bins, path, title="Calibration (test, 10 bins)"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cb = [b[0] for b in bins]; yb = [b[1] for b in bins]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    ax.plot(cb, yb, "o-", label="model")
    ax.set_xlabel("mean confidence per bin"); ax.set_ylabel("fraction exact (grapheme) per bin")
    ax.set_title(title); ax.legend(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
