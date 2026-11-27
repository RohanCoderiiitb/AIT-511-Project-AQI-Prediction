# AIT-511-Project-AQI-Prediction
[Phase 4 · Data and prediction visualization](phase_4_-additional_analysis/B_data_prediction_visualization/README.md) compares 24-hour PM2.5 forecasts and examines two pollution episodes in each evaluation period.

## Air Atlas dashboard

Open `dashboard/index.html` in a browser. The dashboard runs offline. The overview uses archived city-level monthly means, and the model comparison reads exported validation and test scores. The forecast lab runs the saved LightGBM trees in the browser. Try the illustrative scenario, paste one complete numeric feature row from Phase 2, or select the persistence baseline. Forecasts are PM2.5 concentrations at t + 24 hours. The project warning threshold is greater than 90 µg/m³.

After changing project results or retraining LightGBM, run `python3 dashboard/refresh.py` from the repository root to refresh the bundled data and model.
