<div align="center">

# ⏳ TimeFlow v2

### Upload a spreadsheet, get a forecast that explains what it decided and how far to trust it

<img src="https://img.shields.io/badge/FastAPI-engine-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI engine"> <img src="https://img.shields.io/badge/statsmodels-ETS%2C%20ARIMA%2C%20STL-1F2937?style=for-the-badge" alt="statsmodels ETS, ARIMA, STL"> <img src="https://img.shields.io/badge/Chart.js-dashboard-FF6384?style=for-the-badge&logo=chartdotjs&logoColor=white" alt="Chart.js dashboard"> <img src="https://img.shields.io/badge/Render-live-46E3B7?style=for-the-badge&logo=render&logoColor=white" alt="Render live">

[Live app](https://timeflow-v2.onrender.com) &nbsp;|&nbsp; [Journey](docs/JOURNEY.md) &nbsp;|&nbsp; [v1](https://github.com/chaechae618/timeflow-app) &nbsp;|&nbsp; [hard](https://github.com/chaechae618/time-app_hard)

</div>

| 🎯 Problem | 🛠️ What I built | 📈 Result |
|:--|:--|:--|
| Engineers hold production series in spreadsheets but do not know frequency, seasonality or which model to trust | A pipeline that diagnoses the series, runs four classical models, weights them by held-out error and shows every decision on a dashboard | Hidden-horizon test on 5 public series: MASE **1.236** vs **1.521** seasonal naive, wins **10 of 15**<br>Found why v2 is worse than v1 (**0.968**): a weight floor |

| | |
|---|---|
| Context | Hongik University, Time Series Analysis course, assignment 1 (forecasting web app), April 2026 |
| My role | Everything: engine, API, front end, deployment |
| Live app | https://timeflow-v2.onrender.com (Render free plan, first load can take a minute) |
| Stack | FastAPI, statsmodels, scikit-learn, Chart.js |

## 📌 Overview

A web app that turns one uploaded CSV into a forecast without any modelling knowledge.
It detects the frequency and season length, reports gaps, decomposes the series with STL, fits four models (seasonal naive, ETS, ARIMA, STL forecast), blends them by their out-of-sample error and returns the forecast with an interval, model metrics, ACF diagnostics and an optional LLM commentary.

This is the third and final version.
[timeflow-app](https://github.com/chaechae618/timeflow-app) was the first and [time-app_hard](https://github.com/chaechae618/time-app_hard) the second; [docs/JOURNEY.md](docs/JOURNEY.md) explains what changed between them and why.

On a hold-out test over five public series the v2 ensemble reaches **mean MASE 1.236 against 1.521 for the seasonal naive forecast** and beats it in **10 of 15** forecasts.
The same test shows that the first version was better (MASE 0.968, 13 of 15), so this README also explains where v2 lost ground.

## 💡 Why this exists

> 📊 *"Here is our monthly output for the last four years. What happens next quarter?" The engineer asking does not know what ARIMA is, and should not have to.*

Forecasting tools assume the user already knows the frequency of their data, whether it is seasonal, which model family fits and how to check the result. The people I built this for (semiconductor and automotive engineers with series in spreadsheets) do not model data for a living.

For them the useful product is not one best model but a pipeline that **makes the routine decisions, shows what it decided, and says how much to trust the output**. Ten papers on automated forecasting agreed on three points that shaped the design: classical models stay strong on short business series, combining beats picking, and a pipeline must report diagnostics, not a bare number.

**The question:** does the third version actually forecast better than the first two, on data none of them has seen?

## 🏗️ Architecture

```mermaid
%%{init: {"htmlLabels": false}}%%
flowchart LR
    U(["📄 CSV upload"]):::input --> DG["🩺 Diagnose<br/>frequency, gaps, season"]:::rule
    DG --> RV["📏 RevIN<br/>one scale for every model"]:::rule
    RV --> M1["📉 ETS"]:::ai
    RV --> M2["🔁 ARIMA"]:::ai
    RV --> M3["🌊 STL forecast and seasonal naive"]:::ai
    M1 & M2 & M3 --> SC["🧪 Out-of-sample sMAPE<br/>on the last points"]:::rule
    SC --> EN["⚖️ Weighted ensemble<br/>plus interval"]:::ai
    EN --> DB["📊 Dashboard<br/>forecast, STL, ACF, backtest"]:::out
    classDef input fill:#FFF3E0,stroke:#FB8C00,stroke-width:2px,color:#E65100
    classDef ai fill:#EDE7F6,stroke:#7E57C2,stroke-width:2px,color:#4527A0
    classDef rule fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef store fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef out fill:#FCE4EC,stroke:#D81B60,stroke-width:2px,color:#880E4F
    classDef warn fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    classDef hw fill:#ECEFF1,stroke:#546E7A,stroke-width:2px,color:#263238
```

`forecast_engine_final.py` holds the whole pipeline (`run_pipeline`).
`main_redesigned_final.py` is the FastAPI app with `/forecast`, `/news` and `/insight`.
`index_redesigned_final.html` is the single-page dashboard.

## 🧭 Design decisions

| Decision | Alternative we rejected | Why |
|---|---|---|
| Classical models (naive, ETS, ARIMA, STL) | Deep models (N-BEATS, Transformers) | Uploaded series are short (tens to a few hundred points). The free deployment has 512 MB of memory and no GPU |
| Weighted ensemble by out-of-sample sMAPE | Pick the single best model | Model ranking changes from series to series; a blend is rarely the worst |
| Seasonal naive inside the ensemble and as the reference for MASE | Report only MAPE | MAPE explodes near zero and hides whether the model beats the trivial rule |
| Automatic frequency and period detection | Ask the user | The target user does not know what "period 12" means |
| Count gaps on the original upload and report them | Count after cleaning | v1 dropped rows first and reported complete data. (The method label still says interpolation while rows are dropped; see Limitations) |
| LLM commentary as an optional extra (`/insight`) | LLM generates the forecast | Numbers come from the models; the LLM only explains them. Keys are read from environment variables |

## 🚀 Quick start

    pip install -r requirements.txt
    uvicorn main_redesigned_final:app --port 8002
    # open http://localhost:8002 and upload a CSV with a date column and a value column

Optional environment variables: `NEWS_API_KEY` for related news and `OPENAI_API_KEY` for the commentary.
Without them the forecast works; only those two panels are disabled.

## 📊 Evaluation

> [!IMPORTANT]
> On a hidden-horizon test the v2 ensemble beats seasonal naive (MASE **1.236** vs **1.521**) but loses to v1 (**0.968**). The cause is a weight floor that makes all models equal on smooth series such as CO2.

### What the app shows, and what it does not measure

The dashboard's backtest panel refits a plain additive-trend ETS model on rolling windows (`rolling_backtest`), not the ensemble the user is looking at.
So the app never tests the forecast it displays.
`eval/holdout_benchmark.py` does: it cuts the last horizon off five public series that ship with statsmodels, runs `run_pipeline` on the rest, and scores the ensemble against the hidden values at three origins per series.
MASE divides the error by the in-sample error of the seasonal naive rule, so values below 1 mean the forecast beats that rule.

    python eval/holdout_benchmark.py

| Series | Ensemble MASE | Seasonal naive MASE | Ensemble wins |
|---|---|---|---|
| CO2, monthly | 1.584 | 1.092 | 0/3 |
| El Nino sea surface temperature, monthly | 0.790 | 0.889 | 3/3 |
| US real GDP, quarterly | 0.893 | 1.984 | 2/3 |
| Sunspots, yearly | 2.206 | 2.697 | 3/3 |
| Nile flow, yearly | 0.710 | 0.941 | 2/3 |
| **Mean over 15 forecasts** | **1.236** | **1.521** | **10/15** |

### The same test on all three versions

| Version | Models | Mean MASE | Wins |
|---|---|---|---|
| timeflow-app (v1) | ETS, ARIMA, random forest | 0.968 | 13/15 |
| time-app_hard | ETS, ARIMA, random forest | 0.968 | 13/15 |
| **timeflow-v2** | naive, ETS, ARIMA, STL | 1.236 | 10/15 |

v2 lost almost all of its ground on the CO2 series.
Taking the last CO2 origin apart shows why.
The ensemble weight of each model is `1 / max(sMAPE, 1)`, and on a series around 350 ppm every model's out-of-sample sMAPE is below 1 %, so the floor makes the weights almost equal (0.28 for naive, ARIMA and STL, 0.15 for ETS).
Individually, ARIMA scored MASE 1.22, naive 2.11, STL 2.52 and ETS 3.98, so equal weights pulled the blend toward the weaker models.
The weighting works when errors are large and switches itself off when they are small, which is exactly when the choice of model matters most for a smooth trended series.

### Limitations

- Five series and three origins each: enough to compare versions, not to rank against published systems.
- MASE uses in-sample seasonal naive error; on the yearly series the season length is 1, so the reference is the plain naive rule.
- The LLM commentary is not evaluated.
- Gaps: the report calls the gap handling linear interpolation, but the API drops empty rows (`dropna`) before the engine, so a missing month shifts every later value one period earlier. The benchmark series have no gaps, so this is not reflected in the numbers above.

## 🔭 What came next

1. Fill gaps on a regular date index before the engine runs, so the report's "interpolation" is true.
2. Replace the `max(sMAPE, 1)` floor with a scale-free weight (MASE or relative error to naive), so the ensemble still discriminates on smooth series. This is the change that would recover the v1 result.
3. Make the backtest panel run the ensemble itself, so the dashboard reports the error of what it shows.
4. Keep the benchmark in CI so every engine change is compared against the previous version before deploying.
5. The same course's second assignment, [sentinel-anomaly](https://github.com/chaechae618/sentinel-anomaly), reused this upload-diagnose-report pattern for anomaly detection.

## 🗂️ Repository layout

| Path | Contents |
|---|---|
| `forecast_engine_final.py` | Diagnosis, normalisation, STL, four models, ensemble, metrics, ACF, backtest |
| `main_redesigned_final.py` | FastAPI endpoints |
| `index_redesigned_final.html` | Dashboard |
| `eval/holdout_benchmark.py` | Hold-out benchmark on five statsmodels series, with its result file |
| `docs/JOURNEY.md` | How the three versions developed |

## 🧠 What I learned

The metric I trusted inside the app (the backtest panel) was measuring a different model from the one on screen, and I only found out by writing an external test.
A version that looks more complete (more models, MASE in the UI) can still forecast worse, so every engine change needs the same fixed benchmark before and after, not a fresh impression.
