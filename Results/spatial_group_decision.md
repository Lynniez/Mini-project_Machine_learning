# Spatial GroupKFold Decision

**Decision: DO NOT run Spatial GroupKFold** (neither by `sensor_node_id` nor by `field_zone`).

Per the project protocol, spatial cross-validation is only run when group identifiers correspond to stable, distinct physical locations. Diagnostics on `precision_agriculture_dataset.csv` (n = 15,000) show that both candidate columns are randomly assigned rather than tied to real geography.

## Summary of checks

| Candidate | Groups | Obs / group (min-med-max) | Mean lat / lon std (deg) | Median span (km) | Mean pairwise bbox IoU | Cross-mapping | Valid? |
|---|---:|---|---:|---:|---:|---|---|
| `sensor_node_id` | 30 | 453 / 492 / 553 | 0.6920 / 0.5219 | 266.0 x 195.2 | 0.992 | 5-5 zones per sensor (all 30 in all 5 zones) | **No** |
| `field_zone` | 5 | 2924 / 3013 / 3055 | 0.6925 / 0.5221 | 266.9 x 195.9 | 0.999 | 30-30 sensors per zone (all 30 in every zone) | **No** |

## Evidence

1. **Sensor-to-zone mapping is indistinguishable from uniform random assignment.**
   Every sensor (`SN_001`–`SN_030`) appears in every zone (`Zone_A`–`Zone_E`), with counts close to the expected 100 rows per cell (`15,000 / 30 / 5`). A chi-squared independence test gives $\chi^2 = 140.48$, df = 116, $p = 0.0607$.
2. **Coordinates are not fixed per sensor or per zone.**
   Global latitude runs from 10.8003 to 13.1997 (~267 km N-S) and longitude from 78.5001 to 80.2998 (~196 km E-W). A uniform distribution on those exact intervals has standard deviations 0.6926° (lat) and 0.5195° (lon). Each individual sensor has a mean std of 0.6920° (lat) and 0.5219° (lon) — essentially identical to pure uniform sampling. There are 14,957 unique latitudes and 14,929 unique longitudes out of 15,000 rows.
3. **Complete geographic overlap.**
   Pairwise bounding-box IoU averages 0.992 across sensors and 0.999 across zones. Zone A through Zone E occupy the exact same ~52,000 km² rectangle.
4. **Effect on per-sensor timestamps (note for Step 10).**
   Because a different `sensor_node_id` is assigned randomly at each 30-minute step, the gap between consecutive rows of the same sensor averages **14.97 hours** (median 10.50 h, max 134.0 h). Computing lag-1/lag-2 within a sensor therefore mixes very different elapsed times.

## Consequence for Part 1

- **Student A & B:** Do **not** fabricate spatial groups or report `GroupKFold` scores as "unseen-location generalization." Files `splits_spatial.csv` and `splits_spatial.json` are intentionally omitted; `Data/processed/spatial_cv_config.json` records `run_spatial_cv: false`.
- **Report limitation:** Document that spatial/out-of-group validation was excluded because `sensor_node_id`, `field_zone`, and GPS coordinates carry no stable spatial structure in this dataset.
- **Validation used instead:** Stratified K-Fold (exchangeable baseline) and chronological `TimeSeriesSplit` (valid given the regular 30-minute global timestamp grid).

See `Results/Tables/spatial_diagnostics.csv`, `Results/Tables/sensor_zone_cross_tab.csv`, `Results/Tables/sensor_location_detail.csv`, and `Results/Figures/spatial_diagnostics.png`.

## Note on lag features (Step 10)

Lag-1 and lag-2 features are computed over the full 30-minute series, not separately per sensor. Sensor identity is not a stable physical series in this dataset (see point 4 above), so per-sensor lags would mix readings from different elapsed times. Each lag therefore refers to the previous and second-previous timestamp of the whole series.