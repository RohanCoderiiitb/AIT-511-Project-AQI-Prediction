# Experiment D: key numbers from this run

Reference models: tuned Phase 3 settings, trained on 2015-18, row cap 200000 (stratified by station x month). Test-time stresses scored on a 250,000-row stratified sample of 2019. Percentages are changes in MAE relative to the unstressed reference.

## Scorecard

| model | pollutant sensors noise 20% | weather noise 20% | spikes 5% of rows | outages 40% (long, MNAR) | train on 2018 only | unseen stations (25% trained) | new city (LOCO mean) | lockdown: skill change (pts) |
|---|---|---|---|---|---|---|---|---|
| AdaBoost | +2.4 | +0.5 | +5.3 | +8.5 | +0.5 | +2.2 | +1.5 | -4.5 |
| HistGradientBoosting | +1.3 | +1.3 | +2.7 | +6.7 | +2.1 | +3.0 | +3.5 | -9.5 |
| XGBoost | +1.3 | +3.1 | +3.0 | +7.3 | +1.4 | +3.8 | +5.0 | -9.2 |
| LightGBM | +1.1 | +1.9 | +3.7 | +7.3 | +1.3 | +2.7 | +2.2 | -8.7 |
| CatBoost | +1.4 | +2.1 | +3.7 | +7.7 | +0.4 | +3.2 | +3.3 | -20.6 |
| DecisionTree | +2.6 | +0.1 | +8.4 | +7.7 | +1.1 | +2.1 | +1.5 | -3.4 |
| RandomForest | +1.4 | +0.3 | +3.2 | +7.8 | -0.0 | +1.2 | +1.8 | -5.7 |
| Ridge | +1.1 | +1.1 | +7.0 | +7.9 | +0.6 | +4.0 | +1.8 | -14.4 |
| PCA+Ridge | +0.9 | +0.1 | +6.7 | +6.5 | +0.3 | +0.7 | +1.3 | -6.3 |

- pollutant sensors noise 20%: most robust PCA+Ridge (+0.9%), least robust DecisionTree (+2.6%)
- weather noise 20%: most robust DecisionTree (+0.1%), least robust XGBoost (+3.1%)
- spikes 5% of rows: most robust HistGradientBoosting (+2.7%), least robust DecisionTree (+8.4%)
- outages 40% (long, MNAR): most robust PCA+Ridge (+6.5%), least robust AdaBoost (+8.5%)
- train on 2018 only: most robust RandomForest (-0.0%), least robust HistGradientBoosting (+2.1%)
- unseen stations (25% trained): most robust PCA+Ridge (+0.7%), least robust Ridge (+4.0%)
- new city (LOCO mean): most robust PCA+Ridge (+1.3%), least robust XGBoost (+5.0%)
- lockdown: skill change (pts): most robust DecisionTree (+3.4 pts lost), least robust CatBoost (+20.6 pts lost)
- Average robustness rank (1 = most robust): PCA+Ridge 2.1, RandomForest 3.7, LightGBM 5.0, DecisionTree 5.1, HistGradientBoosting 5.1, AdaBoost 5.4, CatBoost 6.0, Ridge 6.1, XGBoost 6.3.

## Noise

- With 50% pollutant-sensor noise the models' MAE rises by 5.4% to 11.9%; persistence rises by 41.8% (it copies the noisy reading directly).

## Missing data

- short MCAR, 60% outages: MAE change +1.0% to +3.2%.
- long MCAR, 60% outages: MAE change +10.4% to +13.5%.
- long MNAR, 60% outages: MAE change +9.4% to +12.2%.

## Elasticity (physical sanity)

- 48 of 72 model x input responses have the expected physical sign; 5 are flat (|mean change| < 0.05 µg/m³, the model ignores that input there) and 10 have the opposite sign.
- Opposite sign: AdaBoost / 24h mean wind +1 m/s (+0.44 µg/m³); HistGradientBoosting / 24h mean wind +1 m/s (+2.35 µg/m³); XGBoost / 24h mean wind +1 m/s (+1.25 µg/m³); LightGBM / 24h mean wind +1 m/s (+1.77 µg/m³); CatBoost / 24h mean wind +1 m/s (+0.65 µg/m³); DecisionTree / 24h mean wind +1 m/s (+0.26 µg/m³); RandomForest / 24h mean wind +1 m/s (+0.68 µg/m³); Ridge / 24h mean wind +1 m/s (+2.70 µg/m³); PCA+Ridge / 24h mean wind +1 m/s (+0.36 µg/m³); PCA+Ridge / rain +5 mm in 24h (+0.05 µg/m³).
- Wind +1 m/s changes the forecast by AdaBoost -0.09, HistGradientBoosting -1.58, XGBoost -1.02, LightGBM -1.18, CatBoost -0.99, DecisionTree -0.09, RandomForest -0.25, Ridge -4.43, PCA+Ridge -0.38 µg/m³.

## Input groups

- Largest MAE increase when one group is perturbed (mean over models): calendar (target time) [permuted] +1.7%, PM2.5 lags [noise 20% (multiplicative)] +1.3%, weather (observed, up to t) [noise 0.2 sd (additive)] +1.1%, location [permuted] +0.6%.

## Training years (val 2019 MAE, mean over models)

- 2015-17 (no 2018): 28.67
- 2015-18 (reference): 28.36
- 2016-18: 28.40
- 2017-18: 28.45
- 2018 only: 28.60

## Stations (val MAE, mean over models and draws)

- trained on 25% of stations: seen 30.55, unseen 28.57 (reference trained on all stations, same unseen rows: 27.86)
- trained on 50% of stations: seen 30.54, unseen 27.18 (reference trained on all stations, same unseen rows: 26.73)
- trained on 75% of stations: seen 29.67, unseen 25.78 (reference trained on all stations, same unseen rows: 25.73)

## Time shift (skill vs persistence, mean over models)

- 2019 Jan-Jun (same months as test): +0.132
- 2020 25 Mar-Jun (lockdown): +0.018
- 2020 Jan-24 Mar (pre-lockdown): +0.107
- val 2019: +0.110
- Adversarial AUC val 2019 (measured inputs only): 0.977; top drifting: wx_ps, wx_rh_mean24h, fire_cnt_300km_72h, miss_PM10, wx_qv2m, fire_cnt_100km_72h
- Adversarial AUC val 2019 (all 93 inputs): 0.997; top drifting: doy_cos, doy_sin, wx_rh_mean24h, days_from_diwali, fire_cnt_300km_72h, lat
- Adversarial AUC test 2020H1 (measured inputs only): 0.997; top drifting: fire_cnt_300km_72h, wx_rh_mean24h, wx_ps, pm25_mean168h, co_mean24h, wx_qv2m
- Adversarial AUC test 2020H1 (all 93 inputs): 1.000; top drifting: month, wx_rh_mean24h, pm25_mean168h, doy_sin, doy_cos, lat
- Adversarial AUC 2020 lockdown (measured inputs only): 0.999; top drifting: pm25_mean168h, wx_rh_mean24h, wx_ps, fire_cnt_300km_72h, no2_mean24h, co_mean24h
- Adversarial AUC 2020 lockdown (all 93 inputs): 1.000; top drifting: month, doy_cos, pm25_mean168h, doy_sin, lat, wx_rh_mean24h

## Seeds

- MAE standard deviation over seeds: AdaBoost 0.099, CatBoost 0.031, DecisionTree 0.070, HistGradientBoosting 0.044, LightGBM 0.007, PCA+Ridge 0.045, RandomForest 0.056, Ridge 0.025, XGBoost 0.036. Differences between models smaller than about 2 sd are within training noise.
