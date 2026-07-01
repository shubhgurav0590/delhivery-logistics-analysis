# Delhivery Logistics Data Analysis

End-to-end EDA, feature engineering, and business analysis on Delhivery's shipment scan data (~145K scan-level rows → 14.8K trip-level records). Built as a data engineering / data analyst case study, with findings written up for a non-technical business audience.

## Problem Statement

Delhivery captures shipment movement as multiple scan-level rows per trip, split across legs (source → destination hops) and further split across in-transit scans within each leg. This project cleans and consolidates that data into trip-level records, engineers features for downstream forecasting models, validates Delhivery's internal time/distance fields against the OSRM routing engine, and turns the findings into concrete operational recommendations.

## Key Findings

1. **Actual delivery time runs ~128% over the OSRM routing engine's estimate** on average — worse for local Carting trips (158% over) than long-haul FTL trucking (118% over). Statistically confirmed via paired t-test (p ≈ 0, 99.3% of trips exceed the OSRM estimate).
2. **Data quality issue found in OSRM's own cumulative fields**: `osrm_distance`/`osrm_time` are supposed to only increase during a trip but were found to decrease mid-trip on some legs — traced to a specific leg to confirm it's a genuine logging inconsistency, not an aggregation bug. Segment-level sums are used as the more reliable feature instead.
3. **City-name master data inconsistency**: "Bangalore" and "Bengaluru" are logged as two different cities for the same location, artificially splitting corridor volume in reporting.
4. Trip creation is heavily concentrated in the 8 PM–midnight window, consistent with end-of-day dispatch batching.

Full write-up with charts, hypothesis tests, and business recommendations: [`report/Delhivery_Analysis_Report.docx`](report/Delhivery_Analysis_Report.docx)

## Repo Structure

```
├── scripts/
│   ├── 01_clean_and_merge.py           # missing-value handling, location parsing, scan→leg→trip aggregation
│   ├── 02_eda_and_hypothesis_tests.py  # distributions, paired t-tests, actual vs OSRM comparisons
│   ├── 03_outliers_encoding_scaling.py # IQR capping, one-hot encoding, StandardScaler/MinMaxScaler
│   └── 04_business_insights.py         # corridor/state analysis, route-type gap, time-of-day patterns
├── charts/                             # all generated PNG visualizations
├── report/
│   └── Delhivery_Analysis_Report.docx  # full business report with embedded charts
└── data/
    └── trip_final_capped_encoded.csv   # cleaned, trip-level, outlier-capped, encoded dataset
```

## Methodology

**Row merging** (the core data engineering challenge): each `trip_uuid` breaks into legs, and each leg into multiple scan rows. Cumulative fields (`actual_time`, `osrm_time`, `osrm_distance`) take the max value per leg; segment fields (`segment_actual_time`, etc.) are summed. Legs are then aggregated up to one row per trip by summing across legs.

**Feature engineering**: city/place/code/state parsed out of `source_name`/`destination_name`; month/day/hour/weekday extracted from `trip_creation_time`; `od_time_diff_min` computed from start/end timestamps; `num_legs` as a route-complexity proxy.

**Outlier treatment**: IQR-based, but capped (Winsorized) rather than deleted — long-haul trips are real business volume, not noise. A separate `is_long_haul_outlier` flag preserves them as an identifiable segment.

**Validation**: five paired hypothesis tests comparing timestamp-derived durations, actual vs. OSRM estimates, and cumulative vs. segment-summed fields — used to surface the OSRM data quality issue above rather than just confirm expected relationships.

## Dataset

Raw data (`delhivery_data.csv`, ~55MB) is not included in this repo. It's the public Delhivery shipment scan dataset used in various data science coursework; place it in `data/` and run the scripts in order (01 → 04) to reproduce all outputs.

## Tech Stack

Python · pandas · NumPy · scipy (hypothesis testing) · matplotlib · seaborn · scikit-learn (StandardScaler / MinMaxScaler)

## Author

Shubham (Max) Gurav — [GitHub](https://github.com/shubhgurav0590) · [LinkedIn](https://linkedin.com/in/shubham-gurav-13741521b)
