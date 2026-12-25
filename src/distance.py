"""Algorithm 2 (edit distance, eq. 5) with backtrace + edit-type classification."""
from textproc import (HASANTA, MATRAS, MARKS, NUKTA, KEY_CHARS)


def levenshtein(a, b):
    """d(a,b) for two sequences (lists of units or strings). Eq. (5)."""
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1,
                         cur[j - 1] + 1,
                         prev[j - 1] + (ai != b[j - 1]))
        prev = cur
    return prev[m]


def backtrace(ref, hyp):
    """Returns list of ops (kind, ref_unit, hyp_unit); kind in match/sub/del/ins.
    del = ref unit missing in hyp; ins = extra unit in hyp.
    Tie-break order: diagonal, deletion, insertion (deterministic)."""
    n, m = len(ref), len(hyp)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1,
                          D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("match" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def touches_key(op):
    kind, r, h = op
    return kind != "match" and ((r != "" and r in KEY_CHARS) or (h != "" and h in KEY_CHARS))


def edit_type(op):
    """Classify one code-point edit. Priority: space > conjunct > matra > key letter > other."""
    kind, r, h = op
    if kind == "match":
        return None
    ch = (r, h)
    if " " in ch:
        return "space"
    if HASANTA in ch:
        return "conjunct"
    if any(c in MATRAS or c in MARKS for c in ch if c):
        return "matra"
    if touches_key(op):
        return "key_letter"
    return "other"


EDIT_TYPES = ["matra", "conjunct", "key_letter", "space", "other"]


def line_stats(ref_cp, hyp_cp, ref_g, hyp_g, ref_w, hyp_w):
    """All per-line counts we need for corpus rates + bootstrap."""
    ops = backtrace(ref_cp, hyp_cp)
    types = {t: 0 for t in EDIT_TYPES}
    key_edits = 0
    for op in ops:
        t = edit_type(op)
        if t:
            types[t] += 1
        if touches_key(op):
            key_edits += 1
    d_cp = sum(1 for o in ops if o[0] != "match")
    return {
        "d_cp": d_cp, "n_cp": len(ref_cp),
        "d_g": levenshtein(ref_g, hyp_g), "n_g": len(ref_g),
        "d_w": levenshtein(ref_w, hyp_w), "n_w": len(ref_w),
        "key_edits": key_edits, "n_key": sum(1 for c in ref_cp if c in KEY_CHARS),
        **{"e_" + t: v for t, v in types.items()},
    }
