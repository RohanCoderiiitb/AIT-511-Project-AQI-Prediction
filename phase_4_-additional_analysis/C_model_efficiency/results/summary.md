# Model efficiency

Machine: macOS-15.0.1-arm64-arm-64bit · 4 threads · quick=False

Validation persistence MAE: 31.85

```text
               model  train_rows  train_s  size_MB  peak_extra_MB  batch_us_per_row  single_ms_p50  single_ms_p95    mae   rmse  test_MAE_train_only
             XGBoost      841996   36.821    4.138        456.376             2.394          0.155          0.450 27.273 49.377               20.403
            LightGBM      841996   29.419    0.724        237.519            18.673          0.630          0.771 27.510 49.420               20.500
HistGradientBoosting      841996   64.513    0.665        677.822             4.651          2.947          3.696 27.633 49.839               20.451
            CatBoost      841996   96.274    0.761        396.706             0.268          0.342          0.383 27.898 49.826               21.500
        RandomForest      841996  179.055   16.881         91.570             2.361         13.719         14.628 27.964 50.470               20.796
            AdaBoost      300000  281.949    0.353        117.948             1.661          1.601          1.877 28.783 51.931               21.132
               Ridge      841996    1.289    0.003        536.642             0.370          0.252          0.263 29.017 51.280               22.167
           PCA+Ridge      841996    1.424    0.023        234.062             0.488          0.336          0.350 29.122 51.987               21.502
        DecisionTree      841996   61.010    0.032        167.674             0.090          0.104          0.114 29.407 52.770               21.886
        PCA+LightGBM      841996   24.317    0.791        454.263            18.489          1.068          1.579 30.514 52.221               25.295
```
