"""Algorithm 1 (normalization) + grapheme-cluster segmentation (Section 6.1)."""
import re
import unicodedata

HASANTA = "\u09cd"
NUKTA = "\u09bc"
# dependent vowel signs (matras) + candrabindu/anusvara/visarga + au length mark
MATRAS = set(chr(c) for c in range(0x09BE, 0x09CD)) | {"\u09d7"}   # U+09BE..U+09CC, U+09D7
MARKS = {"\u0982", "\u0983", "\u0981"}                              # ং ঃ ঁ
BN_DIGITS = set("০১২৩৪৫৬৭৮৯")
# Key (look-alike) set. য় and ড় are য/ড + nukta after NFC, so the nukta is in the set.
KEY_CHARS = set("শষসণনযডবর") | {NUKTA} | BN_DIGITS

# dependent = attaches to the previous cluster
DEPENDENT = MATRAS | MARKS | {NUKTA}


def normalize(s, stats=None):
    """Algorithm 1. stats (dict) counts removed ZWJ/ZWNJ if given."""
    s = unicodedata.normalize("NFC", str(s))
    if stats is not None:
        stats["zw_removed"] = stats.get("zw_removed", 0) + s.count("\u200d") + s.count("\u200c")
    s = s.replace("\u200d", "").replace("\u200c", "")
    # Bangla digits stay Bangla (we do NOT map them to ASCII)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def code_points(s):
    return list(s)


def graphemes(s):
    """Grapheme clusters by the rule in Section 6.1.
    - a hasanta and the code point after it stay with the preceding base
    - dependent vowels / marks stay on the cluster they attach to
    """
    out = []
    join_next = False
    for ch in s:
        if join_next and out:
            out[-1] += ch
            join_next = False
        elif ch in DEPENDENT and out:
            out[-1] += ch
        elif ch == HASANTA and out:
            out[-1] += ch
            join_next = True
        else:
            out.append(ch)
    return out


def words(s):
    return s.split(" ") if s else []
