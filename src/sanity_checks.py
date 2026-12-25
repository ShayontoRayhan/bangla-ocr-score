"""Section 7.1 unit tests: run these BEFORE anything else."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from textproc import normalize, code_points, graphemes
from distance import levenshtein


def check():
    # row 1: কলম -> কলন : 1 substitution (ম/ন), CER 1/3
    r, h = normalize("কলম"), normalize("কলন")
    assert levenshtein(code_points(r), code_points(h)) == 1
    assert abs(1 / len(code_points(r)) - 1 / 3) < 1e-12
    # row 2: কা -> ক : 1 code point edit, CER_cp = 1/2, grapheme CER = 1
    r, h = normalize("কা"), normalize("ক")
    assert len(code_points(r)) == 2 and levenshtein(code_points(r), code_points(h)) == 1
    assert len(graphemes(r)) == 1 and len(graphemes(h)) == 1
    assert levenshtein(graphemes(r), graphemes(h)) == 1          # grapheme CER = 1/1
    # conjunct stays one cluster: ক্ষ = ক + ্ + ষ
    assert len(graphemes("ক্ষ")) == 1
    assert graphemes("বিশ্বাস") == ["বি", "শ্বা", "স"]
    print("Section 7.1 sanity checks PASSED")


if __name__ == "__main__":
    check()
