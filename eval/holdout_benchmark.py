"""Hold-out benchmark for the TimeFlow forecast engine in this repository.

The app's own "backtest" panel refits a plain additive-trend ETS model, not
the ensemble it shows, so it does not measure the forecast the user sees.
This script measures the ensemble itself: it cuts the last horizon off five
public series that ship with statsmodels (no download), runs the engine's
run_pipeline on the rest, and scores the ensemble forecast against the
cut-off values. Three forecast origins per series, each one horizon apart.

The yardstick is MASE: mean absolute error divided by the in-sample error of
the seasonal naive forecast (repeat the value one season ago). MASE below 1
means the forecast beats that naive rule on the training data's scale. The
seasonal naive forecast itself is scored the same way for comparison.

    pip install -r requirements.txt
    python eval/holdout_benchmark.py
"""
from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]


def load_engine():
    path = next(p for p in sorted(ROOT.glob("forecast_engine*.py")))
    spec = importlib.util.spec_from_file_location("engine", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path.name


def datasets() -> dict[str, tuple[pd.Series, int, int]]:
    """name -> (series with a DatetimeIndex, season length, horizon)."""
    import statsmodels.api as sm
    out = {}
    co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
    out["co2 (monthly)"] = (co2, 12, 12)
    el = sm.datasets.elnino.load_pandas().data
    vals = el.drop(columns="YEAR").to_numpy().ravel()
    idx = pd.date_range(f"{int(el.YEAR.iloc[0])}-01-01", periods=len(vals), freq="MS")
    out["El Nino SST (monthly)"] = (pd.Series(vals, index=idx), 12, 12)
    mac = sm.datasets.macrodata.load_pandas().data
    idx = pd.date_range(f"{int(mac.year.iloc[0])}-01-01", periods=len(mac), freq="QS")
    out["US real GDP (quarterly)"] = (pd.Series(mac.realgdp.to_numpy(), index=idx), 4, 8)
    ss = sm.datasets.sunspots.load_pandas().data
    idx = pd.date_range(f"{int(ss.YEAR.iloc[0])}-01-01", periods=len(ss), freq="YS")
    out["Sunspots (yearly)"] = (pd.Series(ss.SUNACTIVITY.to_numpy(), index=idx), 1, 10)
    nile = sm.datasets.nile.load_pandas().data
    idx = pd.date_range(f"{int(nile.year.iloc[0])}-01-01", periods=len(nile), freq="YS")
    out["Nile flow (yearly)"] = (pd.Series(nile.volume.to_numpy(), index=idx), 1, 10)
    return out


def mase(actual, pred, train, m):
    scale = np.mean(np.abs(train[m:] - train[:-m]))
    return float(np.mean(np.abs(actual - pred)) / scale)


def smape(actual, pred):
    return float(np.mean(2 * np.abs(actual - pred) / (np.abs(actual) + np.abs(pred) + 1e-10)) * 100)


def main() -> None:
    engine, name = load_engine()
    lines = [f"TimeFlow hold-out benchmark, engine {name}", ""]
    header = f"{'series':<26}{'ensemble MASE':>14}{'naive MASE':>12}{'ensemble sMAPE':>16}{'naive sMAPE':>13}{'wins':>6}"
    lines.append(header)
    all_e, all_n, wins, total = [], [], 0, 0
    for label, (series, m, h) in datasets().items():
        e_mase, n_mase, e_smape, n_smape, w = [], [], [], [], 0
        for k in (3, 2, 1):
            cut = len(series) - k * h
            train, actual = series.iloc[:cut], series.iloc[cut:cut + h].to_numpy()
            df = pd.DataFrame({"date": train.index, "value": train.to_numpy()})
            res = engine.run_pipeline(df, "date", "value", horizon=h)
            pred = np.asarray(res["ensemble"]["pred"], dtype=float)[:h]
            tr = train.to_numpy()
            naive = np.array([tr[len(tr) - m + (i % m)] for i in range(h)])
            e_mase.append(mase(actual, pred, tr, m))
            n_mase.append(mase(actual, naive, tr, m))
            e_smape.append(smape(actual, pred))
            n_smape.append(smape(actual, naive))
            w += e_mase[-1] < n_mase[-1]
        all_e += e_mase
        all_n += n_mase
        wins += w
        total += 3
        lines.append(f"{label:<26}{np.mean(e_mase):>14.3f}{np.mean(n_mase):>12.3f}"
                     f"{np.mean(e_smape):>15.2f}%{np.mean(n_smape):>12.2f}%{w:>4}/3")
    lines += ["", f"mean MASE over {total} forecasts: ensemble {np.mean(all_e):.3f}, seasonal naive {np.mean(all_n):.3f}",
              f"ensemble better than seasonal naive in {wins} of {total} forecasts"]
    text = "\n".join(lines)
    print(text)
    (ROOT / "eval" / "holdout_benchmark_result.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
