# MFE411TC Case 2 reproducibility

The analysis requires Python 3.12 and authorized local access to Cut.csv.
The original data, fitted models and row-level predictions are excluded.

1. Install dependencies with `python -m pip install -r requirements.txt`.
2. Run `python analyse.py /path/to/Cut.csv --out outputs`.
3. Compare the split sizes, SHA-256, seed 42 and package versions in the audit.
   The code checks the expected schema and emits aggregate diagnostics only.
