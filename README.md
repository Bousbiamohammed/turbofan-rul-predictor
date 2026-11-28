# Turbofan Engine RUL Predictor

Predictive maintenance with machine learning: given 17 sensor readings from a
turbofan engine, predict how many flight cycles remain before failure
(Remaining Useful Life, RUL).

**Live demo:** https://bousbiamohammed.github.io/turbofan-rul-predictor/
Runs entirely in your browser - the trained model ships as JSON and inference
is plain JavaScript. No server, no installs, no data leaves your machine.

## What it does

- Trains a gradient-boosting regressor on the **NASA CMAPSS turbofan
  degradation dataset** (FD001 subset: 100 engines run to failure).
- Evaluates on 100 unseen test engines and reports the measured metrics
  below.
- Ships an interactive demo (`index.html` + `app.js`, served by GitHub
  Pages). The demo loads three real test engines at different degradation
  stages, shows the prediction next to the ground truth, and lets you edit
  any sensor value to see the prediction change.

## Benchmark results (held-out test set, 100 engines)

These numbers measure the model on this public research dataset. They are a
benchmark, nothing more: this is a learning project, not a tool for real
maintenance decisions.

| Metric | Value |
|---|---|
| RMSE | 18.54 cycles |
| MAE | 13.28 cycles |
| Predictions within 10 cycles of truth | 57% of engines |

Example engines shipped with the demo:

| Engine | Stage | True RUL | Predicted RUL |
|---|---|---|---|
| 25 | early degradation | 145* | 117.5 |
| 19 | mid degradation | 87 | 109.9 |
| 34 | late degradation | 7 | 8.0 |

\* RUL is capped at 125 cycles during training (standard piecewise-linear
target), so predictions saturate near 125 for healthy engines.

Known limitations: per-cycle prediction without temporal smoothing, RUL cap
of 125, FD001 only (single operating condition).

## How this was built (honest version)

This project was AI-assisted: the repo owner's AI assistant wrote and ran
the training pipeline, exported the model, and built the demo, working on
the owner's request. The owner's background is electrical and industrial
maintenance, which is why predictive maintenance was the theme, and he is
learning ML. We document this openly rather than pretend otherwise.

## Reproduce

```bash
pip install -r requirements.txt
python train_model.py
```

The script downloads the three CMAPSS FD001 files on first run (they are
public but not committed to this repo), trains, prints test metrics, and
rewrites `rul_model.json` (the demo's `model-data.js` is generated from the
same export).

## Repo layout

Everything sits at the repo root so GitHub Pages can serve the demo directly:

```
train_model.py          full pipeline: download, features, training, evaluation, export
rul_model.json          exported model + scaler + example engines
sample_predictions.csv  first 10 test-set predictions
index.html / app.js / style.css / model-data.js   browser demo
```

The raw CMAPSS files (train/test trajectories, ground-truth RUL) download
automatically on first run - see `DATA_URLS` in `train_model.py`.

## Dataset

A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage Propagation Modeling
for Aircraft Engine Run-to-Failure Simulation", International Conference on
Prognostics and Health Management (PHM), 2008. Data: NASA Ames Prognostics
Data Repository (https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/),
a public collection of datasets donated for prognostic-algorithm research.
Per NASA's terms, users employ the data at their own risk.

## Why predictive maintenance

The repo owner works around machines and maintenance. Predicting failures
before they happen is where that world meets ML - a fitting first project
to publish, built honestly and documented end to end.
