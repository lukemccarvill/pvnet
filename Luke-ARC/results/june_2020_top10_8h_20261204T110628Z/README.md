# June 2020 top-10, 8-hour pilot

Copy the compact `test_metrics.json`, post-hoc `validation_metrics.json`, and
`top10_gsp_manifest.json` from the matching ARC run directory into this
folder. Then run the plotting script from the repository root to create four
figures: equal-weight mean and per-GSP lead-time MAE for validation and test,
plus a tidy CSV.

The underlying Zarr stores and checkpoint remain in the ARC data area.
