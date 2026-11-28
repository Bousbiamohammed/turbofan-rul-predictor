#!/usr/bin/env python3
"""
Train a Remaining Useful Life (RUL) predictor on the NASA CMAPSS
turbofan degradation dataset (FD001 subset).

Pipeline:
  1. Load train/test trajectories and ground-truth RUL.
  2. Drop near-constant sensors (standard practice for FD001).
  3. Cap RUL at 125 cycles (piecewise-linear target, standard practice).
  4. Standardize sensor features using TRAIN statistics only.
  5. Train a gradient-boosting regressor.
  6. Evaluate on the last cycle of each test engine (RMSE / MAE).
  7. Download the CMAPSS data files on first run (not committed).
  8. Export the model + scaler + example engines to JSON so the
     companion web demo (repo root, served by GitHub Pages) can run inference entirely in the
     browser with no server and no external dependencies.

Dataset citation:
  A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage Propagation
  Modeling for Aircraft Engine Run-to-Failure Simulation", International
  Conference on Prognostics and Health Management (PHM), 2008.
"""

import json
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_URLS = {
    # NASA CMAPSS FD001, mirrored verbatim from the NASA Ames Prognostics
    # Data Repository. Downloaded on first run; not committed to the repo.
    "train_FD001.txt": "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master/train_FD001.txt",
    "test_FD001.txt": "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master/test_FD001.txt",
    "RUL_FD001.txt": "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master/RUL_FD001.txt",
}


def ensure_data():
    import os
    import urllib.request
    for name, url in DATA_URLS.items():
        if not os.path.exists(name):
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(url, name)


RUL_CAP = 125
SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
# Sensors with (near-)constant readings in FD001 carry no signal.
DROP_SENSORS = ["sensor_1", "sensor_5", "sensor_6", "sensor_10",
                "sensor_16", "sensor_18", "sensor_19"]
FEATURE_COLS = (SETTING_COLS +
                [s for s in SENSOR_COLS if s not in DROP_SENSORS])


def load_split(path, rul_path=None):
    cols = (["unit", "cycle"] + SETTING_COLS + SENSOR_COLS)
    df = pd.read_csv(path, sep=r"\s+", header=None, names=cols)
    if rul_path is None:  # training split: RUL derived from trajectory end
        last = df.groupby("unit")["cycle"].max()
        df["rul"] = df.apply(
            lambda r: last[r["unit"]] - r["cycle"], axis=1)
    else:                 # test split: true RUL at last observed cycle
        true_rul = pd.read_csv(rul_path, header=None, names=["true_rul"])
        true_rul["unit"] = true_rul.index + 1
        last_rows = (df.sort_values("cycle")
                       .groupby("unit").tail(1)
                       .merge(true_rul, on="unit"))
        last_rows["rul"] = last_rows["true_rul"]
        return last_rows.reset_index(drop=True)
    return df


def main():
    ensure_data()
    train = load_split("train_FD001.txt")
    test_last = load_split("test_FD001.txt", "RUL_FD001.txt")

    train["rul"] = train["rul"].clip(upper=RUL_CAP)

    mean = train[FEATURE_COLS].mean()
    std = train[FEATURE_COLS].std().replace(0, 1.0)
    X_train = (train[FEATURE_COLS] - mean) / std
    y_train = train["rul"].values
    X_test = (test_last[FEATURE_COLS] - mean) / std
    y_test = test_last["rul"].values

    model = GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.08,
        subsample=0.9, random_state=42)
    model.fit(X_train, y_train)

    pred = np.clip(model.predict(X_test), 0, None)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    mae = float(mean_absolute_error(y_test, pred))
    print(f"Test engines:      {len(y_test)}")
    print(f"RMSE:              {rmse:.2f} cycles")
    print(f"MAE:               {mae:.2f} cycles")
    print(f"Mean |true-pred|:  within 10 cycles for "
          f"{(np.abs(y_test - pred) <= 10).mean() * 100:.0f}% of engines")

    # ---- export for the browser demo ----
    trees = []
    for est in model.estimators_.ravel():
        t = est.tree_
        trees.append({
            "feature": t.feature.tolist(),
            "threshold": [float(x) for x in t.threshold],
            "children_left": t.children_left.tolist(),
            "children_right": t.children_right.tolist(),
            "value": [float(v[0][0]) for v in t.value],
        })

    # Example engines for the demo: real test-set engines with
    # early / mid / late degradation stages and their TRUE RUL.
    picks = {"early": int(np.argmax(y_test)),
             "mid": int(np.argsort(np.abs(y_test - np.median(y_test)))[0]),
             "late": int(np.argmin(y_test))}
    examples = []
    for stage, idx in picks.items():
        row = test_last.iloc[idx]
        examples.append({
            "engine": int(row["unit"]),
            "stage": stage,
            "cycle": int(row["cycle"]),
            "true_rul": int(row["rul"]),
            "predicted_rul": round(float(pred[idx]), 1),
            "readings": {c: round(float(row[c]), 4) for c in FEATURE_COLS},
        })

    export = {
        "metadata": {
            "dataset": "NASA CMAPSS FD001",
            "rul_cap": RUL_CAP,
            "test_rmse_cycles": round(rmse, 2),
            "test_mae_cycles": round(mae, 2),
            "n_estimators": 200,
            "max_depth": 3,
            "learning_rate": 0.08,
        },
        "feature_names": FEATURE_COLS,
        "scaler_mean": [float(mean[c]) for c in FEATURE_COLS],
        "scaler_std": [float(std[c]) for c in FEATURE_COLS],
        "init": float(model.init_.constant_[0][0])
                if hasattr(model.init_, "constant_") else float(model.init_),
        "learning_rate": model.learning_rate,
        "trees": trees,
        "examples": examples,
    }
    with open("rul_model.json", "w") as f:
        json.dump(export, f)
    print(f"Exported rul_model.json "
          f"({len(trees)} trees, {len(FEATURE_COLS)} features)")

    # Also export test predictions for the README table
    sample = pd.DataFrame({
        "engine": test_last["unit"].astype(int),
        "true_rul": y_test.astype(int),
        "predicted_rul": np.round(pred, 1),
    }).head(10)
    sample.to_csv("sample_predictions.csv", index=False)


if __name__ == "__main__":
    main()
