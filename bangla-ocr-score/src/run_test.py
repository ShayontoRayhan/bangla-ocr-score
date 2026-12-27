"""STAGE 2: open the TEST split ONCE, using the frozen results/params.json. Nothing is fit here."""
import argparse, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from data import load_pairs, clean_and_report, sha256
from metrics import build_stats, corpus_rates, corpus_score, bootstrap_by_document, edit_mix
from distance import backtrace, edit_type, touches_key
from textproc import code_points
import confidence as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def main(data_path, force=False):
    pp = os.path.join(RES, "params.json")
    if not os.path.exists(pp):
        sys.exit("Run fit_freeze.py first (params.json missing).")
    if sha256(pp) != open(pp + ".sha256").read().strip():
        sys.exit("params.json changed after freezing! Re-run fit_freeze.py (on train/val only).")
    mp = os.path.join(RES, "metrics.json")
    if os.path.exists(mp) and not force:
        print("metrics.json exists -> test already opened. Reprinting saved numbers (use --force to recompute).")
        return print_table(json.load(open(mp, encoding="utf-8")))

    fz = json.load(open(pp, encoding="utf-8"))
    w, cols = tuple(fz["weights"]), fz["feature_cols"]
    params = np.array(fz["conf_params"]); wordset = set(fz["wordlist"])

    df = load_pairs(data_path)
    df, rep = clean_and_report(df)
    te_df = df[df.split == "test"]
    zw = {}
    te = build_stats(te_df, zw)

    X = np.array([C.features(o, wordset, fz["median_len"]) for o in te["ocr_n"]])[:, cols]
    te["conf"] = C.predict(X, params)
    y = te["exact_g"].values

    rates = corpus_rates(te)
    S = corpus_score(te, w)
    ci = bootstrap_by_document(te, w, 1000, seed=0)
    e, bins = C.ece(te["conf"].values, y)
    out = {
        "n_docs": int(te["doc_id"].nunique()), "n_lines": int(len(te)),
        "rates": rates, "gap_cp_minus_g": rates["CER_cp"] - rates["CER_g"],
        "S": S, "weights": list(w), "val_S_at_freeze": fz["val_at_freeze"]["S"],
        "ci95_doc_bootstrap": ci, "edit_mix": edit_mix(te),
        "mean_conf": float(te["conf"].mean()), "brier": C.brier(te["conf"], y),
        "brier_base_rate": C.brier(np.full(len(y), y.mean()), y),
        "ece": e, "bins": bins, "exact_line_rate": float(y.mean()),
        "zw_chars_removed_test": int(zw.get("zw_removed", 0)),
        "param_count": fz["param_count"],
    }
    json.dump(out, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    C.plot_calibration(bins, os.path.join(RES, "calibration.pdf"))

    # ten failing lines (y=0), >=5 involving key set or a matra
    bad = te[te["exact_g"] == 0].copy()
    pri = bad[(bad["key_edits"] > 0) | (bad["e_matra"] > 0)]
    rest = bad.drop(pri.index)
    pick = pd.concat([pri.sample(min(5, len(pri)), random_state=0),
                      rest.sample(min(5, len(rest)), random_state=0)])
    if len(pick) < 10:
        extra = bad.drop(pick.index)
        pick = pd.concat([pick, extra.sample(min(10 - len(pick), len(extra)), random_state=0)])
    pick[["doc_id", "line_id", "source", "gt_n", "ocr_n", "conf", "d_cp", "d_g", "e_matra", "e_conjunct",
          "e_key_letter", "e_space", "e_other"]].to_csv(os.path.join(RES, "ten_failing_lines.csv"),
                                                      index=False, encoding="utf-8")
    # appendix: backtrace of one test line
    ln = pick.iloc[0]
    with open(os.path.join(RES, "backtrace.txt"), "w", encoding="utf-8") as f:
        f.write(f"doc={ln['doc_id']} line={ln['line_id']}\nref: {ln['gt_n']}\nhyp: {ln['ocr_n']}\n\n")
        for op in backtrace(code_points(ln["gt_n"]), code_points(ln["ocr_n"])):
            if op[0] != "match":
                f.write(f"{op[0]:4s} ref='{op[1]}' hyp='{op[2]}'  type={edit_type(op)}  key={touches_key(op)}\n")
    print_table(out)


def print_table(m):
    r, ci = m["rates"], m["ci95_doc_bootstrap"]
    print("=== TEST TABLE (frozen system) ===")
    print(f"docs={m['n_docs']} lines={m['n_lines']}  params={m['param_count']}")
    print(f"CER_cp  {r['CER_cp']:.4f}  CI {ci['CER_cp'][0]:.4f}-{ci['CER_cp'][1]:.4f}")
    print(f"CER_g   {r['CER_g']:.4f}  CI {ci['CER_g'][0]:.4f}-{ci['CER_g'][1]:.4f}")
    print(f"gap (cp - g) {m['gap_cp_minus_g']:+.4f}")
    print(f"WER     {r['WER']:.4f}  CI {ci['WER'][0]:.4f}-{ci['WER'][1]:.4f}")
    print(f"CER_key {r['CER_key']:.4f}")
    print(f"S       {m['S']:.4f}  CI {ci['S'][0]:.4f}-{ci['S'][1]:.4f}   (val S at freeze {m['val_S_at_freeze']:.4f})")
    print(f"mean c {m['mean_conf']:.4f}  Brier {m['brier']:.4f} (base-rate {m['brier_base_rate']:.4f})  ECE {m['ece']:.4f}")
    print("edit mix share:", {k: round(v, 3) for k, v in m["edit_mix"]["share"].items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(a.data, a.force)
