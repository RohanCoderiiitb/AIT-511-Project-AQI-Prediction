# Model efficiency

Machine: macOS-15.0.1-arm64-arm-64bit · 4 threads · quick=False

Validation persistence MAE: 31.85

```text
               model  train_rows  train_s  size_MB  peak_extra_MB  batch_us_per_row  single_ms_p50  single_ms_p95    mae   rmse  test_MAE_train_only
             XGBoost      841996   37.676    4.138        525.713             2.376          0.150          0.389 27.273 49.377               20.403
            LightGBM      841996   31.292    0.724        571.720            15.220          0.532          0.670 27.510 49.420               20.500
HistGradientBoosting      841996   62.121    0.665        582.992             4.491          2.874          3.108 27.633 49.839               20.451
            CatBoost      841996  131.017    0.761        307.626             0.336          0.338          0.553 27.898 49.826               21.500
        RandomForest      841996  187.749   16.881         95.748             2.286         13.529         13.797 27.964 50.470               20.796
            AdaBoost      300000  282.500    0.353         85.180             1.649          1.545          1.634 28.783 51.931               21.132
               Ridge      841996   10.131    0.003        797.671             0.371          0.247          0.255 29.018 51.272               22.181
           PCA+Ridge      841996    1.072    0.023        709.886             0.489          0.329          0.341 29.122 51.987               21.502
        DecisionTree      841996   59.403    0.032        111.493             0.090          0.100          0.108 29.407 52.770               21.886
        PCA+LightGBM      841996   26.214    0.791        487.145            19.030          0.786          0.920 30.514 52.221               25.295
```
