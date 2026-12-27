"""STAGE 1: design on train/val ONLY, then freeze every parameter into results/params.json.
The test split is NOT touched here (it is not even evaluated)."""
import argparse, json, os, sys, hashlib
from collections import Counter
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from data import load_pairs, clean_and_report, sha256
from metrics import (build_stats, corpus_rates, corpus_score, fit_weights, edit_mix, bootstrap_by_document)
import confidence as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


class LOOWordSet:
    """Word list for a TRAIN line = tokens from OTHER train documents only (no self-leak)."""
    def __init__(self, total, doc_counter):
        self.total, self.doc = total, doc_counter
    def __contains__(self, tok):
        return self.total.get(tok, 0) - self.doc.get(tok, 0) > 0


def feature_matrix(t, wordset_for_row, median_len):
    return np.array([C.features(o, wordset_for_row(i, d), median_len)
                     for i, (o, d) in enumerate(zip(t["ocr_n"], t["doc_id"]))])


def main(data_path, keep=None):
    os.makedirs(RES, exist_ok=True)
    df = load_pairs(data_path)
    df, rep = clean_and_report(df, os.path.join(RES, "data_report.json"))
    rep["data_file"] = os.path.basename(data_path); rep["data_sha256"] = sha256(data_path)
    json.dump(rep, open(os.path.join(RES, "data_report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    tr_df, va_df = df[df.split == "train"], df[df.split == "val"]      # test intentionally ignored
    tr, va = build_stats(tr_df), build_stats(va_df)

    # ---- score weights: rule = inverse std of line-level rates on train; check on val
    w = fit_weights(tr)
    w_eq = (1 / 3, 1 / 3, 1 / 3)
    S_val = corpus_score(va, w); S_val_eq = corpus_score(va, w_eq)

    # ---- confidence
    total = Counter()
    per_doc = {}
    for d, g in tr.groupby("doc_id"):
        c = C.build_wordlist(g["gt_n"]); per_doc[d] = c; total.update(c)
    median_len = float(np.median(tr["ocr_n"].str.len()))
    final_wordset = set(total.keys())          # list used for val/test (all train gt tokens)
    Xtr = feature_matrix(tr, lambda i, d: LOOWordSet(total, per_doc[d]), median_len)
    Xva = feature_matrix(va, lambda i, d: final_wordset, median_len)
    ytr, yva = tr["exact_g"].values, va["exact_g"].values

    def run(cols):
        p = C.fit_confidence(Xtr[:, cols], ytr)
        cv = C.predict(Xva[:, cols], p)
        return p, C.brier(cv, yva), C.ece(cv, yva)[0]

    all_cols = list(range(6)) if keep is None else keep
    params, br, ec = run(all_cols)
    base_rate_br = C.brier(np.full(len(yva), ytr.mean()), yva)

    # ---- validation ablations (the "Control" row)
    ablation = {"weights_fitted_S": S_val, "weights_equal_S": S_val_eq, "feature_removed": {}}
    for j in all_cols:
        cols = [c for c in all_cols if c != j]
        _, b2, e2 = run(cols)
        ablation["feature_removed"][C.FEATURES[j]] = {"val_brier": b2, "val_ece": e2,
                                                     "delta_brier": b2 - br}

    names = ["wc", "ww", "wk"]
    ptable = [{"name": n, "value": v, "formula": "eq.(2)", "fit_on": "train"} for n, v in zip(names, w)]
    ptable.append({"name": "b", "value": float(params[0]), "formula": "eq.(3)", "fit_on": "train"})
    for k, j in enumerate(all_cols):
        ptable.append({"name": "theta_" + C.FEATURES[j], "value": float(params[1 + k]),
                       "formula": "eq.(3)", "fit_on": "train"})
    ptable.append({"name": "median_train_ocr_len", "value": median_len, "formula": "feature f4", "fit_on": "train"})
    assert len(ptable) <= 12, f"too many parameters: {len(ptable)}"

    frozen = {"weights": list(w), "feature_cols": all_cols, "conf_params": [float(x) for x in params],
              "median_len": median_len, "wordlist": sorted(final_wordset),
              "param_count": len(ptable), "param_table": ptable,
              "val_at_freeze": {"S": S_val, "brier": br, "ece": ec, "brier_base_rate": base_rate_br,
                                **corpus_rates(va)}}
    path = os.path.join(RES, "params.json")
    json.dump(frozen, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"val": frozen["val_at_freeze"], "ablation": ablation, "val_edit_mix": edit_mix(va),
               "val_bootstrap": bootstrap_by_document(va, w, 200)},
              open(os.path.join(RES, "val_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    # checksum so run_test.py can prove nothing was edited after freezing
    open(path + ".sha256", "w").write(sha256(path))

    print("=== FROZEN (train/val only) ===")
    print("data:", rep["lines_by_split"], "docs:", rep["docs_by_split"])
    print("weights (wc,ww,wk) =", [round(x, 4) for x in w])
    print("val rates:", {k: round(v, 4) for k, v in corpus_rates(va).items()})
    print(f"val S fitted={S_val:.4f}  equal-weights={S_val_eq:.4f}")
    print(f"val Brier={br:.4f} (base-rate {base_rate_br:.4f})  val ECE={ec:.4f}")
    print("parameter count =", len(ptable), "(<= 12)")
    for r in ptable:
        print(f"  {r['name']:35s} {r['value']:+.5f}   {r['formula']}")
    print("ablation (val):", json.dumps(ablation, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    main(ap.parse_args().data)
