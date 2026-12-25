"""Per-line stats table, corpus error rates (eq. 1), score S (eq. 2), document bootstrap (6.5)."""
import numpy as np
import pandas as pd
from textproc import normalize, code_points, graphemes, words
from distance import line_stats, EDIT_TYPES


def build_stats(df, zw_stats=None):
    """df needs columns gt, ocr. Returns df + normalized strings + per-line counts."""
    rows = []
    for gt, ocr in zip(df["gt"], df["ocr"]):
        r = normalize(gt, zw_stats)
        h = normalize(ocr, zw_stats)
        rows.append({"gt_n": r, "ocr_n": h,
                     **line_stats(code_points(r), code_points(h),
                                  graphemes(r), graphemes(h), words(r), words(h))})
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out["exact_g"] = (out["d_g"] == 0).astype(int)   # y label for the confidence
    return out


def _rate(num, den):
    return float(num) / float(den) if den > 0 else 0.0


def corpus_rates(t):
    """Eq. (1) on a stats table (or a subset of it)."""
    return {
        "CER_cp": _rate(t["d_cp"].sum(), t["n_cp"].sum()),
        "CER_g": _rate(t["d_g"].sum(), t["n_g"].sum()),
        "WER": _rate(t["d_w"].sum(), t["n_w"].sum()),
        "CER_key": _rate(t["key_edits"].sum(), t["n_key"].sum()),
    }


def score(cer_g, wer, cer_key, w):
    """Eq. (2). w = (wc, ww, wk), positive, sum 1. Clipped to [0,1] (rates can exceed 1)."""
    wc, ww, wk = w
    err = (wc * cer_g + ww * wer + wk * cer_key) / (wc + ww + wk)
    return float(min(1.0, max(0.0, 1.0 - err)))


def corpus_score(t, w):
    r = corpus_rates(t)
    return score(r["CER_g"], r["WER"], r["CER_key"], w)


def line_rates(t):
    """Line-level rates (used only to FIT the weights on train)."""
    return pd.DataFrame({
        "cer_g": t["d_g"] / t["n_g"].clip(lower=1),
        "wer": t["d_w"] / t["n_w"].clip(lower=1),
        "cer_key": t["key_edits"] / t["n_key"].clip(lower=1),
    }).clip(upper=1.0)


def fit_weights(train_t):
    """Rule (written in the paper): w_j proportional to 1/std_j of the line-level error rate j on train.
    So every component contributes equally to the spread of the score. 2 free parameters."""
    sd = line_rates(train_t).std(ddof=0).values
    sd = np.where(sd < 1e-9, 1e-9, sd)
    w = (1.0 / sd)
    w = w / w.sum()
    return tuple(float(x) for x in w)


def bootstrap_by_document(t, w, n_boot=1000, seed=0):
    """Resample DOCUMENTS with replacement; a drawn doc contributes all its lines."""
    rng = np.random.default_rng(seed)
    cols = ["d_cp", "n_cp", "d_g", "n_g", "d_w", "n_w", "key_edits", "n_key"]
    per_doc = t.groupby("doc_id")[cols].sum()
    arr = per_doc.values.astype(float)
    nd = len(arr)
    res = {"CER_cp": [], "CER_g": [], "WER": [], "S": []}
    for _ in range(n_boot):
        s = arr[rng.integers(0, nd, nd)].sum(axis=0)
        cer_cp, cer_g, wer, ck = (_rate(s[0], s[1]), _rate(s[2], s[3]),
                                  _rate(s[4], s[5]), _rate(s[6], s[7]))
        res["CER_cp"].append(cer_cp); res["CER_g"].append(cer_g); res["WER"].append(wer)
        res["S"].append(score(cer_g, wer, ck, w))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in res.items()}


def edit_mix(t):
    tot = {k: int(t["e_" + k].sum()) for k in EDIT_TYPES}
    s = sum(tot.values())
    return {"counts": tot, "share": {k: (v / s if s else 0.0) for k, v in tot.items()}}
