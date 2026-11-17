# Phase 1 EDA summary


## 1. Inventory

| file         |    rows |   cols |   stations |   cities | start               | end                 |   duplicate (station,time) |
|:-------------|--------:|-------:|-----------:|---------:|:--------------------|:--------------------|---------------------------:|
| station_day  |  108035 |     21 |        110 |       26 | 2015-01-01 00:00:00 | 2020-07-01 00:00:00 |                          0 |
| station_hour | 2589083 |     21 |        110 |       26 | 2015-01-01 01:00:00 | 2020-07-01 00:00:00 |                          0 |

_(full table: tables/inventory.csv)_

stations.csv: 230 stations, 127 cities, 21 states. Status counts: {'Active': 131, nan: 97, 'Inactive': 2}
Units (CPCB): all pollutants in ug/m3 except CO in mg/m3.

Rows per station (from the finest file available):
|                        |   rows | first               | last                |   pm25_available |
|:-----------------------|-------:|:--------------------|:--------------------|-----------------:|
| ('DL007', 'Delhi')     |  48192 | 2015-01-01 01:00:00 | 2020-07-01 00:00:00 |         0.575033 |
| ('DL033', 'Delhi')     |  48192 | 2015-01-01 01:00:00 | 2020-07-01 00:00:00 |         0.508902 |
| ('DL021', 'Delhi')     |  48192 | 2015-01-01 01:00:00 | 2020-07-01 00:00:00 |         0.755312 |
| ('DL013', 'Delhi')     |  48192 | 2015-01-01 01:00:00 | 2020-07-01 00:00:00 |         0.599664 |
| ('DL008', 'Delhi')     |  48192 | 2015-01-01 01:00:00 | 2020-07-01 00:00:00 |         0.46018  |
| ('UP012', 'Lucknow')   |  48192 | 2015-01-01 01:00:00 | 2020-07-01 00:00:00 |         0.811608 |
| ('TN001', 'Chennai')   |  48192 | 2015-01-01 01:00:00 | 2020-07-01 00:00:00 |         0.807727 |
| ('UP014', 'Lucknow')   |  48192 | 2015-01-01 01:00:00 | 2020-07-01 00:00:00 |         0.808786 |
| ('TN004', 'Chennai')   |  48192 | 2015-01-01 01:00:00 | 2020-07-01 00:00:00 |         0.69138  |
| ('TN003', 'Chennai')   |  48192 | 2015-01-01 01:00:00 | 2020-07-01 00:00:00 |         0.686276 |
| ('MH005', 'Mumbai')    |  48192 | 2015-01-01 01:00:00 | 2020-07-01 00:00:00 |         0.328063 |
| ('KA009', 'Bengaluru') |  48192 | 2015-01-01 01:00:00 | 2020-07-01 00:00:00 |         0.780627 |
| ('KA003', 'Bengaluru') |  48192 | 2015-01-01 01:00:00 | 2020-07-01 00:00:00 |         0.766995 |
| ('GJ001', 'Ahmedabad') |  48192 | 2015-01-01 01:00:00 | 2020-07-01 00:00:00 |         0.645937 |
| ('DL014', 'Delhi')     |  48128 | 2015-01-03 17:00:00 | 2020-07-01 00:00:00 |         0.447307 |

_(full table: tables/rows_per_station.csv)_

| City               |   stations |    rows |
|:-------------------|-----------:|--------:|
| Delhi              |         38 | 1087388 |
| Bengaluru          |         10 |  287564 |
| Hyderabad          |          6 |  209831 |
| Chennai            |          4 |  153648 |
| Lucknow            |          5 |  146210 |
| Mumbai             |         10 |  131750 |
| Kolkata            |          7 |   75717 |
| Jaipur             |          3 |   74032 |
| Gurugram           |          4 |   67804 |
| Patna              |          6 |   64031 |
| Ahmedabad          |          1 |   48192 |
| Visakhapatnam      |          1 |   35053 |
| Thiruvananthapuram |          2 |   29971 |
| Amritsar           |          1 |   29269 |
| Jorapokhar         |          1 |   28025 |
| Amaravati          |          1 |   22784 |
| Brajrajnagar       |          1 |   22468 |
| Talcher            |          1 |   22161 |
| Guwahati           |          1 |   12002 |
| Coimbatore         |          1 |    9229 |
| Shillong           |          1 |    7402 |
| Chandigarh         |          1 |    7263 |
| Bhopal             |          1 |    6903 |
| Kochi              |          1 |    3854 |
| Ernakulam          |          1 |    3852 |
| Aizawl             |          1 |    2680 |

_(full table: tables/rows_per_city.csv)_

|   year |   rows |   stations |
|-------:|-------:|-----------:|
|   2015 | 177232 |         25 |
|   2016 | 234909 |         29 |
|   2017 | 322686 |         50 |
|   2018 | 615388 |         78 |
|   2019 | 776778 |        102 |
|   2020 | 462090 |        110 |

_(full table: tables/rows_per_year.csv)_
![station_timeline_pm25](figures/station_timeline_pm25.png)

## 2. Value ranges (day)

|         |   count |   mean |    std |   min |    1% |    50% |    99% |   99.9% |     max |   negatives |   zeros | unit   |
|:--------|--------:|-------:|-------:|------:|------:|-------:|-------:|--------:|--------:|------------:|--------:|:-------|
| PM2.5   |   86410 |  80.27 |  76.53 |  0.02 |  6.99 |  55.95 | 371.77 |  581.62 | 1000    |           0 |       0 | ug/m3  |
| PM10    |   65329 | 157.97 | 123.42 |  0.01 | 16.77 | 122.09 | 585.38 |  792.87 | 1000    |           0 |       0 | ug/m3  |
| NO      |   90929 |  23.12 |  34.49 |  0.01 |  0.68 |  10.29 | 178.02 |  256.7  |  470    |           0 |       0 | ug/m3  |
| NO2     |   91488 |  35.24 |  29.51 |  0.01 |  1.84 |  27.21 | 139.74 |  236.04 |  448.05 |           0 |       0 | ug/m3  |
| NOx     |   92535 |  41.2  |  45.15 |  0    |  0    |  26.66 | 226.86 |  318.97 |  467.63 |           0 |    4776 | ug/m3  |
| NH3     |   59930 |  28.73 |  24.9  |  0.01 |  1.4  |  23.59 | 117.55 |  245.14 |  418.9  |           0 |       0 | ug/m3  |
| CO      |   95037 |   1.61 |   4.37 |  0    |  0    |   0.91 |  20.74 |   56.57 |  175.81 |           0 |    7280 | mg/m3  |
| SO2     |   82831 |  12.26 |  12.98 |  0.01 |  1.06 |   8.95 |  63.23 |  139.72 |  195.65 |           0 |       0 | ug/m3  |
| O3      |   82467 |  38.13 |  39.13 |  0.01 |  2.77 |  30.84 | 186.25 |  507.89 |  963    |           0 |       0 | ug/m3  |
| Benzene |   76580 |   3.36 |  11.16 |  0    |  0    |   1.21 |  27.83 |  131.08 |  455.03 |           0 |   12602 | ug/m3  |
| Toluene |   69333 |  15.35 |  29.35 |  0    |  0    |   4.33 | 145.97 |  269.44 |  454.85 |           0 |   10455 | ug/m3  |
| Xylene  |   22898 |   2.42 |   6.47 |  0    |  0    |   0.4  |  26.73 |   83.42 |  170.37 |           0 |    6083 | ug/m3  |
| AQI     |   87025 | 179.75 | 131.32 |  8    | 31    | 132    | 588.76 | 1032.9  | 2049    |           0 |       0 | index  |

_(full table: tables/value_ranges_day.csv)_

## 2. Value ranges (hour)

|         |            count |   mean |    std |   min |    1% |    50% |    99% |   99.9% |     max |   negatives |   zeros | unit   |
|:--------|-----------------:|-------:|-------:|------:|------:|-------:|-------:|--------:|--------:|------------:|--------:|:-------|
| PM2.5   |      1.94139e+06 |  80.86 |  89.48 |  0.01 |  3.75 |  52.59 | 433.85 |  853.65 | 1000    |           0 |       0 | ug/m3  |
| PM10    |      1.46983e+06 | 158.48 | 139.79 |  0.01 | 11.49 | 116.25 | 691.75 |  958.68 | 1000    |           0 |       0 | ug/m3  |
| NO      |      2.03537e+06 |  22.79 |  48.46 |  0.01 |  0.33 |   7.15 | 265.31 |  452.98 |  500    |           0 |       0 | ug/m3  |
| NO2     |      2.06011e+06 |  35.24 |  34.98 |  0.01 |  1.18 |  24.79 | 165.61 |  319.9  |  499.99 |           0 |       0 | ug/m3  |
| NOx     |      2.09828e+06 |  40.55 |  55.91 |  0    |  0    |  22.86 | 301.62 |  465.25 |  500    |           0 |  117924 | ug/m3  |
| NH3     |      1.35246e+06 |  28.71 |  27.53 |  0.01 |  1.12 |  22.35 | 129.1  |  298.93 |  499.97 |           0 |       0 | ug/m3  |
| CO      |      2.08978e+06 |   1.5  |   6.29 |  0    |  0    |   0.8  |  13.53 |   66.96 |  498.57 |           0 |  181502 | mg/m3  |
| SO2     |      1.84635e+06 |  12.12 |  14.67 |  0.01 |  0.35 |   8.25 |  72.51 |  163.66 |  199.96 |           0 |       0 | ug/m3  |
| O3      |      1.86311e+06 |  38.06 |  47.11 |  0.01 |  1    |  24.75 | 189.65 |  549    |  997    |           0 |       0 | ug/m3  |
| Benzene |      1.7275e+06  |   3.31 |  12.14 |  0    |  0    |   0.96 |  31.8  |  143.42 |  498.07 |           0 |  392342 | ug/m3  |
| Toluene |      1.54672e+06 |  14.9  |  33.3  |  0    |  0    |   3.4  | 162.24 |  391.49 |  499.99 |           0 |  312987 | ug/m3  |
| Xylene  | 513979           |   2.45 |   8.97 |  0    |  0    |   0.2  |  29.1  |  122.84 |  499.99 |           0 |  208359 | ug/m3  |
| AQI     |      2.01889e+06 | 180.17 | 140.41 |  5    | 28    | 131    | 592    | 1217    | 3133    |           0 |       0 | index  |

_(full table: tables/value_ranges_hour.csv)_

## 3. Missingness (day)

|         |   missing_frac |
|:--------|---------------:|
| CO      |          0.12  |
| NOx     |          0.143 |
| NO2     |          0.153 |
| NO      |          0.158 |
| AQI     |          0.194 |
| PM2.5   |          0.2   |
| SO2     |          0.233 |
| O3      |          0.237 |
| Benzene |          0.291 |
| Toluene |          0.358 |
| PM10    |          0.395 |
| NH3     |          0.445 |
| Xylene  |          0.788 |

_(full table: tables/missing_overall_day.csv)_

By year:
|   year |   PM2.5 |   PM10 |   NO |   NO2 |   NOx |   NH3 |   CO |   SO2 |   O3 |   Benzene |   Toluene |   Xylene |   AQI |
|-------:|--------:|-------:|-----:|------:|------:|------:|-----:|------:|-----:|----------:|----------:|---------:|------:|
|   2015 |    0.41 |   0.81 | 0.19 |  0.21 |  0.14 |  0.68 | 0.19 |  0.29 | 0.35 |      0.44 |      0.4  |     0.81 |  0.42 |
|   2016 |    0.49 |   0.78 | 0.4  |  0.43 |  0.38 |  0.76 | 0.33 |  0.42 | 0.55 |      0.48 |      0.46 |     0.84 |  0.47 |
|   2017 |    0.5  |   0.7  | 0.46 |  0.45 |  0.39 |  0.75 | 0.27 |  0.54 | 0.57 |      0.39 |      0.41 |     0.73 |  0.51 |
|   2018 |    0.13 |   0.32 | 0.11 |  0.09 |  0.08 |  0.39 | 0.07 |  0.2  | 0.17 |      0.26 |      0.31 |     0.79 |  0.11 |
|   2019 |    0.07 |   0.23 | 0.05 |  0.04 |  0.06 |  0.31 | 0.05 |  0.13 | 0.1  |      0.22 |      0.34 |     0.8  |  0.06 |
|   2020 |    0.09 |   0.21 | 0.07 |  0.06 |  0.07 |  0.29 | 0.06 |  0.13 | 0.12 |      0.24 |      0.35 |     0.76 |  0.07 |

_(full table: tables/missing_by_year_day.csv)_

By season:
| season       |   PM2.5 |   PM10 |   NO |   NO2 |   NOx |   NH3 |   CO |   SO2 |   O3 |   Benzene |   Toluene |   Xylene |   AQI |
|:-------------|--------:|-------:|-----:|------:|------:|------:|-----:|------:|-----:|----------:|----------:|---------:|------:|
| Winter       |    0.18 |   0.38 | 0.12 |  0.11 |  0.12 |  0.43 | 0.11 |  0.22 | 0.21 |      0.29 |      0.35 |     0.78 |  0.17 |
| Summer       |    0.2  |   0.39 | 0.16 |  0.16 |  0.14 |  0.44 | 0.12 |  0.24 | 0.24 |      0.29 |      0.35 |     0.79 |  0.19 |
| Monsoon      |    0.23 |   0.42 | 0.19 |  0.19 |  0.18 |  0.47 | 0.14 |  0.25 | 0.26 |      0.29 |      0.38 |     0.8  |  0.22 |
| Post-monsoon |    0.17 |   0.39 | 0.14 |  0.14 |  0.12 |  0.43 | 0.11 |  0.23 | 0.22 |      0.29 |      0.34 |     0.78 |  0.18 |

_(full table: tables/missing_by_season_day.csv)_
![missingness_year_city_day](figures/missingness_year_city_day.png)

Non-randomness check: median PM10 when PM2.5 is missing = 85.8, when present = 125.1
PM2.5 gap length (consecutive missing day steps): n_gaps=1210, median=2, p90=14, p99=363, max=1699
| size         |   gaps |
|:-------------|-------:|
| (0.0, 1.0]   |    535 |
| (1.0, 3.0]   |    317 |
| (3.0, 7.0]   |    157 |
| (7.0, 30.0]  |    126 |
| (30.0, 90.0] |     40 |
| (90.0, inf]  |     35 |

_(full table: tables/gap_lengths_day.csv)_

## 3. Missingness (hour)

|         |   missing_frac |
|:--------|---------------:|
| NOx     |          0.19  |
| CO      |          0.193 |
| NO2     |          0.204 |
| NO      |          0.214 |
| AQI     |          0.22  |
| PM2.5   |          0.25  |
| O3      |          0.28  |
| SO2     |          0.287 |
| Benzene |          0.333 |
| Toluene |          0.403 |
| PM10    |          0.432 |
| NH3     |          0.478 |
| Xylene  |          0.801 |

_(full table: tables/missing_overall_hour.csv)_

By year:
|   year |   PM2.5 |   PM10 |   NO |   NO2 |   NOx |   NH3 |   CO |   SO2 |   O3 |   Benzene |   Toluene |   Xylene |   AQI |
|-------:|--------:|-------:|-----:|------:|------:|------:|-----:|------:|-----:|----------:|----------:|---------:|------:|
|   2015 |    0.45 |   0.82 | 0.26 |  0.27 |  0.21 |  0.7  | 0.36 |  0.36 | 0.4  |      0.51 |      0.5  |     0.82 |  0.45 |
|   2016 |    0.55 |   0.81 | 0.48 |  0.5  |  0.45 |  0.79 | 0.52 |  0.5  | 0.59 |      0.55 |      0.54 |     0.86 |  0.51 |
|   2017 |    0.56 |   0.74 | 0.52 |  0.51 |  0.44 |  0.77 | 0.37 |  0.59 | 0.61 |      0.43 |      0.46 |     0.75 |  0.54 |
|   2018 |    0.17 |   0.35 | 0.16 |  0.14 |  0.12 |  0.42 | 0.12 |  0.25 | 0.22 |      0.29 |      0.35 |     0.8  |  0.13 |
|   2019 |    0.12 |   0.27 | 0.1  |  0.08 |  0.1  |  0.35 | 0.09 |  0.17 | 0.14 |      0.25 |      0.37 |     0.82 |  0.09 |
|   2020 |    0.14 |   0.26 | 0.12 |  0.1  |  0.11 |  0.32 | 0.1  |  0.18 | 0.17 |      0.28 |      0.39 |     0.78 |  0.1  |

_(full table: tables/missing_by_year_hour.csv)_

By season:
| season       |   PM2.5 |   PM10 |   NO |   NO2 |   NOx |   NH3 |   CO |   SO2 |   O3 |   Benzene |   Toluene |   Xylene |   AQI |
|:-------------|--------:|-------:|-----:|------:|------:|------:|-----:|------:|-----:|----------:|----------:|---------:|------:|
| Winter       |    0.22 |   0.41 | 0.17 |  0.16 |  0.16 |  0.46 | 0.17 |  0.26 | 0.25 |      0.32 |      0.39 |     0.79 |  0.19 |
| Summer       |    0.25 |   0.43 | 0.22 |  0.21 |  0.18 |  0.47 | 0.19 |  0.29 | 0.28 |      0.34 |      0.4  |     0.8  |  0.22 |
| Monsoon      |    0.28 |   0.45 | 0.25 |  0.24 |  0.23 |  0.5  | 0.22 |  0.3  | 0.31 |      0.34 |      0.43 |     0.82 |  0.25 |
| Post-monsoon |    0.23 |   0.43 | 0.2  |  0.2  |  0.17 |  0.46 | 0.18 |  0.28 | 0.27 |      0.32 |      0.39 |     0.79 |  0.21 |

_(full table: tables/missing_by_season_hour.csv)_
![missingness_year_city_hour](figures/missingness_year_city_hour.png)

Non-randomness check: median PM10 when PM2.5 is missing = 79.6, when present = 119.5
PM2.5 gap length (consecutive missing hour steps): n_gaps=24765, median=2, p90=18, p99=165, max=40736
| size           |   gaps |
|:---------------|-------:|
| (0.0, 1.0]     |  10529 |
| (1.0, 3.0]     |   5946 |
| (3.0, 6.0]     |   2709 |
| (6.0, 24.0]    |   3920 |
| (24.0, 168.0]  |   1423 |
| (168.0, 720.0] |    162 |
| (720.0, inf]   |     76 |

_(full table: tables/gap_lengths_hour.csv)_

## 4. Suspicious readings (day) - observed, not fixed

| pollutant   |   negatives |   in flat runs >= 5 |   flat frac |   isolated spikes |   p99.9 |    max |
|:------------|------------:|--------------------:|------------:|------------------:|--------:|-------:|
| PM2.5       |           0 |                  36 |      0.0003 |                15 |   581.6 | 1000   |
| PM10        |           0 |                   0 |      0      |                 3 |   792.9 | 1000   |
| NO          |           0 |                  53 |      0.0005 |                 8 |   256.7 |  470   |
| NO2         |           0 |                 142 |      0.0013 |                 6 |   236   |  448.1 |
| NOx         |           0 |                5588 |      0.0517 |                 1 |   319   |  467.6 |
| NH3         |           0 |                 138 |      0.0013 |                 0 |   245.1 |  418.9 |
| CO          |           0 |                7061 |      0.0654 |                 3 |    56.6 |  175.8 |
| SO2         |           0 |                  27 |      0.0002 |                 2 |   139.7 |  195.7 |
| O3          |           0 |                  68 |      0.0006 |                 0 |   507.9 |  963   |
| Benzene     |           0 |               12274 |      0.1136 |                 9 |   131.1 |  455   |
| Toluene     |           0 |                9967 |      0.0923 |                 0 |   269.4 |  454.9 |
| Xylene      |           0 |                5736 |      0.0531 |                 7 |    83.4 |  170.4 |

_(full table: tables/faults_day.csv)_
Spikes = value > 5x local rolling median AND above the global 99.9th percentile. Real episodes (Diwali, stubble burning) rise over several steps, so they mostly don't trigger this.

Stations with most PM2.5 values inside flat runs:
| StationId   |   values_in_flat_runs |
|:------------|----------------------:|
| JH001       |                    23 |
| RJ005       |                     7 |
| BR009       |                     6 |

_(full table: tables/flat_pm25_stations_day.csv)_

## 4. Suspicious readings (hour) - observed, not fixed

| pollutant   |   negatives |   in flat runs >= 12 |   flat frac |   isolated spikes |   p99.9 |    max |
|:------------|------------:|---------------------:|------------:|------------------:|--------:|-------:|
| PM2.5       |           0 |                 6581 |      0.0025 |               791 |   853.7 | 1000   |
| PM10        |           0 |                 3509 |      0.0014 |               208 |   958.7 | 1000   |
| NO          |           0 |                 3491 |      0.0013 |               704 |   453   |  500   |
| NO2         |           0 |                 5635 |      0.0022 |               285 |   319.9 |  500   |
| NOx         |           0 |               134594 |      0.052  |               253 |   465.2 |  500   |
| NH3         |           0 |                 3022 |      0.0012 |                75 |   298.9 |  500   |
| CO          |           0 |               170152 |      0.0657 |              1382 |    67   |  498.6 |
| SO2         |           0 |                 4040 |      0.0016 |               264 |   163.7 |  200   |
| O3          |           0 |                 4443 |      0.0017 |                 3 |   549   |  997   |
| Benzene     |           0 |               369397 |      0.1427 |               321 |   143.4 |  498.1 |
| Toluene     |           0 |               294900 |      0.1139 |               295 |   391.5 |  500   |
| Xylene      |           0 |               190766 |      0.0737 |               282 |   122.8 |  500   |

_(full table: tables/faults_hour.csv)_
Spikes = value > 5x local rolling median AND above the global 99.9th percentile. Real episodes (Diwali, stubble burning) rise over several steps, so they mostly don't trigger this.

Stations with most PM2.5 values inside flat runs:
| StationId   |   values_in_flat_runs |
|:------------|----------------------:|
| KA009       |                   653 |
| JH001       |                   621 |
| TG005       |                   387 |
| DL004       |                   340 |
| AP005       |                   324 |
| DL021       |                   286 |
| GJ001       |                   239 |
| UP015       |                   227 |
| BR009       |                   220 |
| RJ005       |                   205 |

_(full table: tables/flat_pm25_stations_hour.csv)_

## 5. Patterns

![pm25_distribution](figures/pm25_distribution.png)
Daily PM2.5 skewness = 2.56 (log1p: -0.06)
![seasonality_by_city](figures/seasonality_by_city.png)
Seasonal mean of each pollutant (all stations):
| season       |   PM2.5 |   PM10 |   NO |   NO2 |   NOx |   NH3 |   CO |   SO2 |   O3 |   Benzene |   Toluene |   Xylene |
|:-------------|--------:|-------:|-----:|------:|------:|------:|-----:|------:|-----:|----------:|----------:|---------:|
| Winter       |   124   |  210.4 | 33.7 |  45.2 |  55.4 |  35.5 |  1.9 |  13.7 | 38.3 |       4.6 |      18.9 |      2.6 |
| Summer       |    62.2 |  145.7 | 17.9 |  32.2 |  35   |  26.1 |  1.4 |  13.3 | 44.7 |       3   |      11.3 |      1.9 |
| Monsoon      |    40.2 |   98.8 | 13.3 |  24.9 |  27.7 |  24.3 |  1.4 |   9.5 | 30.9 |       2.1 |      12   |      2.2 |
| Post-monsoon |   118.6 |  209.6 | 33.6 |  44   |  55.1 |  30.8 |  1.8 |  13.4 | 40.2 |       4.5 |      23.4 |      3.6 |

_(full table: tables/seasonal_means.csv)_
![pm25_weekly_trend](figures/pm25_weekly_trend.png)
![pm25_by_city_box](figures/pm25_by_city_box.png)
Day-of-week means:
|     |   PM2.5 |   NO2 |   CO |
|:----|--------:|------:|-----:|
| Mon |   80.03 | 35.09 | 1.6  |
| Tue |   80.96 | 36    | 1.62 |
| Wed |   81.62 | 36.2  | 1.62 |
| Thu |   82.34 | 36.02 | 1.63 |
| Fri |   79.66 | 35.12 | 1.6  |
| Sat |   77.66 | 34.8  | 1.58 |
| Sun |   79.58 | 33.4  | 1.58 |

_(full table: tables/day_of_week_means.csv)_
![diurnal_profiles](figures/diurnal_profiles.png)
![correlation_daily](figures/correlation_daily.png)
Spearman corr AQI vs PM2.5 = 0.88, AQI vs PM10 = 0.90 (AQI is derived from these, so never a feature).

## 6. Autocorrelation (how predictable is the future from the past?)

Daily PM2.5, lag in days:
|     |   corr |   corr_log |   pairs |
|----:|-------:|-----------:|--------:|
|   1 |  0.854 |      0.902 |   85131 |
|   2 |  0.766 |      0.842 |   84524 |
|   3 |  0.722 |      0.81  |   84125 |
|   7 |  0.649 |      0.762 |   83030 |
|  14 |  0.619 |      0.728 |   81706 |
|  30 |  0.497 |      0.636 |   79402 |
| 365 |  0.649 |      0.695 |   45912 |

_(full table: tables/autocorr_daily_PM2.5.csv)_

Daily AQI, lag in days:
|     |   corr |   corr_log |   pairs |
|----:|-------:|-----------:|--------:|
|   1 |  0.899 |      0.921 |   84973 |
|   2 |  0.816 |      0.856 |   84030 |
|   3 |  0.775 |      0.823 |   83474 |
|   7 |  0.724 |      0.779 |   82227 |
|  14 |  0.696 |      0.745 |   80764 |
|  30 |  0.608 |      0.659 |   78170 |
| 365 |  0.661 |      0.697 |   45022 |

_(full table: tables/autocorr_daily_AQI.csv)_

Hourly PM2.5, lag in hours:
|     |   corr |   corr_log |       pairs |
|----:|-------:|-----------:|------------:|
|   1 |  0.933 |      0.943 | 1.91657e+06 |
|   2 |  0.869 |      0.887 | 1.90514e+06 |
|   3 |  0.813 |      0.845 | 1.89725e+06 |
|   6 |  0.691 |      0.765 | 1.88139e+06 |
|  12 |  0.622 |      0.719 | 1.8601e+06  |
|  24 |  0.72  |      0.791 | 1.84148e+06 |
|  48 |  0.643 |      0.735 | 1.81963e+06 |
| 168 |  0.548 |      0.662 | 1.77897e+06 |

_(full table: tables/autocorr_hourly_PM2.5.csv)_
![autocorr_hourly](figures/autocorr_hourly.png)

## 7. Class balance (unhealthy days)

Station-days with PM2.5 > 90 (Poor or worse): 28.7% of 86,410 non-missing station-days
| season       |   poor_frac |
|:-------------|------------:|
| Winter       |       0.531 |
| Summer       |       0.205 |
| Monsoon      |       0.05  |
| Post-monsoon |       0.493 |

_(full table: tables/poor_frac_by_season.csv)_

| City               |   poor_frac |   days |
|:-------------------|------------:|-------:|
| Lucknow            |       0.481 |   5404 |
| Delhi              |       0.463 |  36744 |
| Gurugram           |       0.429 |   2450 |
| Patna              |       0.415 |   2183 |
| Guwahati           |       0.257 |    501 |
| Ahmedabad          |       0.229 |   1381 |
| Brajrajnagar       |       0.222 |    753 |
| Talcher            |       0.219 |    741 |
| Kolkata            |       0.218 |   3032 |
| Jorapokhar         |       0.195 |    379 |
| Bhopal             |       0.118 |    280 |
| Amritsar           |       0.113 |   1093 |
| Jaipur             |       0.112 |   3057 |
| Chandigarh         |       0.09  |    289 |
| Chennai            |       0.087 |   4976 |
| Visakhapatnam      |       0.078 |   1232 |
| Mumbai             |       0.076 |   3878 |
| Amaravati          |       0.053 |    892 |
| Bengaluru          |       0.024 |   7673 |
| Hyderabad          |       0.018 |   7219 |
| Shillong           |       0.016 |    246 |
| Kochi              |       0.006 |    162 |
| Thiruvananthapuram |       0.003 |   1198 |
| Aizawl             |       0     |    111 |
| Coimbatore         |       0     |    378 |
| Ernakulam          |       0     |    158 |

_(full table: tables/poor_frac_by_city.csv)_

AQI_Bucket distribution (station_day):
| AQI_Bucket   |   frac |   count |
|:-------------|-------:|--------:|
| Good         |  0.051 |    5510 |
| Satisfactory |  0.219 |   23636 |
| Moderate     |  0.272 |   29417 |
| Poor         |  0.106 |   11493 |
| Very Poor    |  0.109 |   11762 |
| Severe       |  0.048 |    5207 |
| nan          |  0.194 |   21010 |

_(full table: tables/aqi_bucket_dist.csv)_
![aqi_bucket_counts](figures/aqi_bucket_counts.png)
PM2.5 top percentiles (daily): p90=176, p95=237, p99=372

## 8. Target candidates: PM2.5 vs AQI

|                           |   non_missing_rows |   frac |   stations_with_>50% |
|:--------------------------|-------------------:|-------:|---------------------:|
| ('station_day', 'PM2.5')  |    86410           |  0.8   |                  102 |
| ('station_day', 'PM10')   |    65329           |  0.605 |                   89 |
| ('station_day', 'AQI')    |    87025           |  0.806 |                  106 |
| ('station_hour', 'PM2.5') |        1.94139e+06 |  0.75  |                  102 |
| ('station_hour', 'PM10')  |        1.46983e+06 |  0.568 |                   89 |
| ('station_hour', 'AQI')   |        2.01889e+06 |  0.78  |                  106 |

_(full table: tables/target_candidates.csv)_
Rule of thumb: the target needs >= 100k non-missing rows after dropping rows where the label is missing.
