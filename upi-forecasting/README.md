# Forecasting monthly UPI transaction volume and value

Machine Learning application project (Problem 37), B.Sc. (H) Computer Science, Ramanujan College, University of Delhi.
Linear, Polynomial, Ridge and Lasso regression on the raw and the log target, chronological validation, seven rolling
test windows, 90% prediction intervals, error by calendar month, and a discussion of over-fitting on exponential growth.

**Author:** Eram Alameen (Roll No. 24075570020)

## Layout (everything the commands below need is in the repository)

```
prepare_data.py          raw NPCI workbooks  ->  data/upi_monthly_cleaned.csv
run_experiments.py       all experiments     ->  results/
requirements.txt
data/raw/                11 original NPCI workbooks (see data/DATA.md for source, licence, access date)
data/upi_monthly_cleaned.csv
results/results.json     every number used in the paper
results/tables/          metrics, predictions, forecasts, error by month (CSV)
results/figures/         fig1 ... fig7 (PNG)
paper/                   LaTeX source (Springer LNCS class), build_paper.py, paper.pdf
```

## Run (fresh clone, no extra arguments needed)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python prepare_data.py           # optional: rebuilds data/upi_monthly_cleaned.csv (output is identical)
python run_experiments.py        # about 30 s; rewrites results/ ; add --quick for a smoke test
```

`run_experiments.py` also accepts `--data PATH` and `--out DIR`, but the defaults are the folders above.
The run is deterministic (bootstrap seed 42); a re-run reproduces `results/results.json` exactly.

Rebuild the paper (needs a LaTeX installation with `pdflatex`):

```bash
python paper/build_paper.py                       # writes paper/generated/*.tex from results/results.json
cp results/figures/*.png paper/figures/
cd paper && pdflatex main && pdflatex main && pdflatex main
```
`build_paper.py` stops with an error if a qualitative claim in the text is no longer supported by the numbers.

## Method in brief

* Modelling window starts Jan 2018; 106 usable months. 16 lag/rolling/calendar features that use months up to t-1 only.
* Raw and log targets; log forecasts are converted back before any metric is computed.
* Every choice (alpha, polynomial degree and input set, target space) is made by forward-chaining
  cross-validation (up to 5 expanding folds of 12 months) on the training months of each window; CV MAPE is
  reported as mean and sd over folds. Test months are used only for scoring.
* Final window: train Jan 2018 - Oct 2025, test Nov 2025 - Oct 2026. Six earlier rolling origins (test windows ending
  Oct 2023 ... Apr 2026) use the same code. Baselines: persistence and 12-month drift.
* Metrics: MAPE, RMSE, MAE, R2, sMAPE; one-step-ahead and 12-month recursive.
* 90% prediction intervals: residual bootstrap of the recursive forecast.
* Forecast for Nov 2026 - Oct 2027 after re-tuning on all data; these are scenarios, not predictions.

## Limitations
Short series, overlapping windows from one growth regime, assumed straight-line bank counts, no external events,
intervals ignore parameter uncertainty. See Section 7 of the paper.

## Use of AI tools
Code, figures and drafts were produced with Claude (Anthropic) from the author's instructions, and the revision
was prepared with Claude from the reviewer's feedback; the author checked the results. See the declaration in the paper.
