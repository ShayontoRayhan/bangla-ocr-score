"""Load + validate the pair table (Section 5) and make a SYNTHETIC demo table for testing the pipeline."""
import json
import os
import hashlib
import numpy as np
import pandas as pd

REQUIRED = ["doc_id", "line_id", "split", "gt", "ocr", "source"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pairs(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(path, dtype=str)
    elif ext == ".tsv":
        df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, encoding="utf-8")
    else:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    df.columns = [c.strip().lower() for c in df.columns]
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        raise ValueError(f"Missing columns: {miss}. Found: {list(df.columns)}")
    return df[REQUIRED].copy()


def clean_and_report(df, out_json=None):
    """Drop bad rows WITH reasons (the paper must list every dropped row's reason)."""
    from textproc import normalize
    rep = {"rows_in": int(len(df)), "dropped": []}
    df = df.copy()
    df["split"] = df["split"].str.strip().str.lower()
    df["source"] = df["source"].str.strip()
    df["ocr"] = df["ocr"].fillna("")

    def drop(mask, reason):
        n = int(mask.sum())
        if n:
            rep["dropped"].append({"reason": reason, "rows": n})
        return df[~mask]

    df = drop(~df["split"].isin(["train", "val", "test"]), "split not in train/val/test")
    df = drop(df["gt"].map(lambda s: normalize(s) == ""), "empty ground truth after normalization")
    df = drop(df.duplicated(["doc_id", "line_id"], keep="first"), "duplicate (doc_id, line_id)")
    df = drop((df["source"] == "group") & (df["split"] != "train"), "added (source=group) line outside train")
    # a document must live in exactly one split
    nsplit = df.groupby("doc_id")["split"].nunique()
    bad = nsplit[nsplit > 1].index
    if len(bad):
        raise ValueError(f"These documents appear in more than one split (leakage!): {list(bad)[:10]}")
    rep["rows_kept"] = int(len(df))
    rep["docs_by_split"] = df.groupby("split")["doc_id"].nunique().to_dict()
    rep["lines_by_split"] = df.groupby("split").size().to_dict()
    rep["lines_by_split_and_source"] = {f"{a}|{b}": int(v) for (a, b), v in df.groupby(["split", "source"]).size().items()}
    rep["added_lines_group"] = int((df["source"] == "group").sum())
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
    return df.reset_index(drop=True), rep


# ---------------------------------------------------------------- synthetic demo data
VOCAB = ("বাংলাদেশ বিশ্ববিদ্যালয় শিক্ষা কম্পিউটার বিজ্ঞান প্রযুক্তি সরকার ভাষা মানুষ দেশের ইতিহাস সংস্কৃতি "
         "অর্থনীতি স্বাধীনতা পরিবার সমাজ নদী পাহাড় গ্রাম শহর বাজার স্কুল কলেজ পরীক্ষা ফল প্রকাশ সময় জীবন "
         "ভালোবাসা স্বপ্ন রাষ্ট্র ব্যবস্থা উন্নয়ন নগর যাত্রী ট্রেন বাস রাস্তা ঢাকা চট্টগ্রাম বই কলম খাতা পড়া "
         "লেখা আজ কাল নতুন পুরোনো বড় ছোট সুন্দর দাম টাকা ২০২৪ ১২৫ ৫০০ শিশু ষষ্ঠ সংখ্যা ণত্ব").split()
LOOKALIKE = {"শ": "ষ", "ষ": "স", "স": "শ", "ণ": "ন", "ন": "ণ", "ব": "র", "র": "ব", "ড": "ড়", "য": "য়",
             "০": "৫", "১": "৭", "৫": "৬", "৬": "৫"}
MATRA_CH = [chr(c) for c in range(0x09BE, 0x09CD)]


def _corrupt(s, p, rng):
    out, i = [], 0
    while i < len(s):
        ch = s[i]
        r = rng.random()
        if ch == " ":
            out.append("" if r < p * 0.6 else ch)            # dropped space
        elif ch in MATRA_CH:
            if r < p * 1.5:
                out.append("")                                 # dropped matra
            elif r < p * 2.2:
                out.append(rng.choice(MATRA_CH))               # wrong matra
            else:
                out.append(ch)
        elif ch == "\u09cd":
            out.append("" if r < p * 1.5 else ch)              # broken conjunct
        elif ch in LOOKALIKE and r < p * 1.2:
            out.append(LOOKALIKE[ch])                          # look-alike letter
        elif r < p * 0.3:
            out.append("")                                     # random deletion
        elif r < p * 0.5:
            out.append(ch + ch)                                # repeated char
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def make_synthetic(path, n_docs=60, seed=0):
    rng = np.random.default_rng(seed)
    pyrng = __import__("random").Random(seed)
    splits = ["train"] * int(n_docs * 0.6) + ["val"] * int(n_docs * 0.2)
    splits += ["test"] * (n_docs - len(splits))
    sources = ["book", "form", "sign", "scan"]
    rows = []
    for d, sp in enumerate(splits):
        doc_p = float(rng.uniform(0.01, 0.12))   # each document has its own noise level
        src = sources[d % 4]
        for l in range(int(rng.integers(25, 45))):
            # 30% of tokens are compounds (two vocab words joined) -> many tokens are unseen in train
            gt = " ".join((pyrng.choice(VOCAB) + pyrng.choice(VOCAB)) if pyrng.random() < 0.3 else pyrng.choice(VOCAB)
                          for _ in range(int(rng.integers(2, 9))))
            rows.append([f"doc{d:03d}", l, sp, gt, _corrupt(gt, doc_p, pyrng), src])
    pd.DataFrame(rows, columns=REQUIRED).to_csv(path, index=False, encoding="utf-8")
    return path
