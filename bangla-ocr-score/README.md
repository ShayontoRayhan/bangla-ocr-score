# Bangla OCR: a low-parameter score and a calibrated confidence

CSE752 research assignment. We measure given OCR output (ground truth vs OCR lines);
we do not build a recognizer.

## Install
    pip install pandas numpy scipy matplotlib openpyxl

## Check (Section 7.1 unit tests)
    python src/sanity_checks.py

## Reprint the test table (from a clean checkout)
    python src/run_test.py --data data/<pair table file>

This prints the saved numbers from results/metrics.json: S, CER (code point),
CER_g, WER, CER_key, Brier score and ECE. Frozen parameters are in results/params.json.

## Re-run everything (needs the pair table in data/)
    python src/fit_freeze.py --data data/<pair table file>   # train/val only, freezes parameters
    python src/run_test.py   --data data/<pair table file>   # opens the test split once

## Parameter count
11 frozen numbers (2 score weights + 1 intercept + 6 confidence coefficients + 1 median length), limit 12.
See the parameter table in the paper and results/params.json.

## Layout
    src/         textproc, distance, metrics, confidence, data, fit_freeze, run_test, sanity_checks
    data/        README.md only (the pair table stays local if it has private pages)
    results/     metrics.json, calibration.pdf, params.json
    report/      report.pdf
