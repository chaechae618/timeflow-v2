# How TimeFlow developed

| Stage | Question | Outcome | Next decision |
|---|---|---|---|
| 1. Literature (early April 2026) | What do automated forecasting pipelines have in common? | Classical models, model combination and diagnostics matter more than model novelty on short series | Build a classical ensemble with visible diagnostics |
| 2. v1, timeflow-app (April 10) | Can one CSV produce a trustworthy forecast in the browser? | ETS, ARIMA and random forest blended by out-of-sample sMAPE, RevIN normalisation, STL, ACF, rolling backtest; deployed on Render | Make the diagnostics honest about messy input |
| 3. time-app_hard (April 12 to 17) | What breaks on real uploads? | Gap reporting with the original null count, linear interpolation, raw-data ACF, related news and LLM commentary endpoints | Strengthen the reference model and the metrics |
| 4. v2 (April 28 to 29) | Does the ensemble beat the trivial rule, and does the user see that? | Seasonal naive and STL forecast added, random forest removed, MASE against seasonal naive in the UI, deployed as the submitted app | Test the shown forecast from outside the app |
| 5. Hold-out benchmark (December 2026) | Which version actually forecasts best? | v1 and hard: MASE 0.968, 13/15 wins. v2: 1.236, 10/15. Cause found in the weight floor | Fix the weighting, run the ensemble in the backtest panel |

## 1. Starting from papers, not from a model

The assignment was open: build a forecasting web app.
I read ten papers on automated forecasting pipelines and benchmarks before choosing anything.
The useful conclusion was negative: on the short, irregular series that a spreadsheet user uploads, deep models do not reliably beat ETS or ARIMA, while combining a few models and showing diagnostics consistently helps.
The deployment target (Render free plan, 512 MB, no GPU) pointed the same way.

## 2. v1: the pipeline

The first version did the routine decisions in order: detect frequency from the dates, pick a season length, normalise with RevIN so that every model sees the same scale, decompose with STL for the user, fit ETS, ARIMA and a lag-feature random forest, and weight them by sMAPE on the last few points.
The README of that version lists XGBoost, but the engine accepts only ETS, ARIMA and random forest: XGBoost was dropped to fit the free plan's memory, and the README was not updated.

## 3. The hard version: messy input

Testing with the course's domain data (FRED semiconductor and production indices, an Intel fab dataset) showed that the diagnostics lied about gaps: the app reported zero missing values because rows were dropped before diagnosis.
The second version counts nulls on the original upload and reports them (its method label says linear interpolation, but the rows are still dropped before the engine, which this review found in December 2026), and adds an ACF of the raw series so the user can see seasonality before any model runs.
It also added two optional panels, related news and an LLM explanation of the forecast, both reading their keys from environment variables.
The forecasting core did not change, which the benchmark later confirmed: v1 and this version produce identical forecasts.

## 4. v2: an honest reference

A forecast with a 3 % error can be impressive or useless depending on how hard the series is, so v2 added a seasonal naive model and reported MASE against it in the interface.
The random forest, which needed lag features and failed on very short uploads, was replaced by an STL-based forecast.
This was the submitted version.

## 5. Testing from outside

Writing this documentation, I checked what the dashboard's backtest panel measures and found that it refits a plain ETS model, not the ensemble.
The app had never been tested on the forecast it shows.
`eval/holdout_benchmark.py` runs the actual `run_pipeline` on five public series with the last horizon hidden.
The result reversed my assumption that v2 was the best version: v1 scored mean MASE 0.968 and v2 1.236.
The cause is the weighting rule `1 / max(sMAPE, 1)`: when every model's error is below 1 %, as on the CO2 series, the floor makes all weights equal, and the poor ETS and STL forecasts drag the blend away from ARIMA.
The fix, a scale-free weight, is the first item in the README's roadmap.
