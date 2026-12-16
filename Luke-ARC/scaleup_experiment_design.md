# PVNet scale-up experiment design

**Status:** agreed pilot settings; first 8-hour coverage workflow prepared  
**Updated:** 15 December 2026

This document records the run assumptions, how they compare with the repository
reference and the completed plumbing smoke test, and the remaining decisions
for the later 2020–2021 experiment.

## Research objective

Compare a satellite + NWP PVNet baseline against the same model augmented with
sparse irradiance measurements. Keep dates, GSPs, targets, splits, model size,
training procedure, and evaluation identical between paired runs; the sensor
input should be the intended experimental difference.

The first one-month run is a data and compute pilot, not a robust estimate of
forecast skill.

## Published reference curve

For context, `Luke-ARC/analysis/visualise_three_month_pilot_results.ipynb`
overlays the June and August pilot test nMAE curves with digitized validation
curves from Figure 1 of the [ICLR 2024 TCCML workshop paper](https://s3.us-east-1.amazonaws.com/climate-change-ai/papers/iclr2024/46/paper.pdf).
The paper's UKV + EUMETSAT model is the closest modality match; its full-input
UKV + IFS + EUMETSAT curve is also shown. The crop, digitized CSV, method, and
comparison limits are documented under `Luke-ARC/results/paper_reference/`.

Treat this as a visual reference, not a controlled benchmark. The paper
reports validation nMAE over 317 GSPs, with 32,000 validation samples from
2022-05-08 through 2023-05-07, after training on 1.6 million samples from
2020-01-01 through 2022-05-07. Its training period therefore includes our
2020 pilot dates, and the paper's GSP cohort, sample mix, and training history
differ substantially from the June-only top-10 pilot.

## Satellite gaps and operational fallback decision

The local RSS time-coordinate audit (`Luke-ARC/validation/audit_satellite_time_coverage.py`)
found annual scan coverage of 92.29% in 2020 and 83.93% in 2021. Most losses
come from long archive outages (late January/early February 2020, February to
early March 2021, and November to early December 2021); many other months have
near-complete coverage. The detailed machine-local reports are written under
`Luke/data/to_gitignore/satellite_audit/` and are intentionally not tracked.

The user recalls that Peter described current RSS latency as approximately
five minutes in a 2026 meeting. This is a user-reported operational update, not
independently verified here; the public 2022 OCF report described much longer
latency. The archived `uk-pvnet-app` README documents checks for 5-minute and
15-minute data, a 5% NaN threshold, interpolation of gaps up to 15 minutes, and
NaN padding for the newest timestamps within model delay. That precedent does
not by itself establish that retrospective interpolation is valid for this
experiment: any interpolated frame must have been available by the forecast
issue time.

**Decision:** treat missing 5-minute RSS scans as gaps in the main paired
baseline/irradiance experiment. Do not add 15-minute MSG 0° imagery or fill RSS
gaps for now. First select common origins from actual MIDAS, RSS, UKV, and
PV_Live overlap. If the long RSS outages materially constrain a viable
train/validation/test split, evaluate MSG as a separate, explicitly documented
fallback or sensitivity analysis after confirming EUMETSAT access, licensing,
processing, and temporal alignment. Keep the satellite inputs and valid origins
identical between the paired models.

The existing MIDAS notebook audit (section 6) has been run: it parsed 83
stations, with 81 and 79 stations meeting the notebook's 80% annual GHI
completeness threshold in 2020 and 2021 respectively. A local all-station
preliminary join is implemented in `Luke-ARC/validation/audit_midas_rss_gsp_overlap.py`; it uses
the frozen June-pilot top-10 manifest, cached MIDAS files and station metadata,
and the RSS missing-scan reports. It writes monthly summaries under the ignored
`Luke/data/to_gitignore/overlap_audit/` folder. Distance is descriptive only
and does not filter stations or GSP origins. The temporal screen counts an
origin as MIDAS-covered if any cached station has a finite, version-1, one-hour
GHI observation no more than 60 minutes old; the 80% monthly threshold is
reported descriptively, not used to exclude stations. With all stations
eligible, all ten GSPs have MIDAS/RSS-overlap origins in every month, and RSS
outages dominate in January 2020, February 2021, and November–December 2021.
An earlier draft used a 50-km filter and is superseded; do not interpret its
counts as the agreed overlap screen.

These are screening results, not final usable training counts. The one-hour
as-of rule is provisional; MIDAS quality flags and exact interval/time-zone
semantics still need interpretation. The preliminary June 2020 four-source
join is now complete for the frozen top 10: all 1,440 candidate half-hour
origins have UKV, PV_Live target-window, and MIDAS temporal availability, while
1,432 have the complete seven-frame RSS context. Thus the current intersection
is 1,432 origins per GSP (14,320 GSP-origin pairs). MIDAS validity is based on
any station in the cached UK-wide set, so it says that some GHI is available
at that time; it does not claim that a particular station is useful for each
GSP. Keep distance descriptive for later spatial/result analysis, not as a
coverage filter.

The July 2020 join is also complete: PV_Live returned complete timestamps and
generation for all ten GSPs over the context window; UKV has 1,429/1,488 valid
origins, RSS has 1,485/1,488, and the four-source intersection has 1,426/1,488
origins per GSP. MIDAS is temporally available at all origins under the current
global-station rule. The July audit therefore points to UKV as the main
availability constraint. The July `missing_cycles.csv` confirms ten
consecutive unavailable 3-hour initializations from 2020-07-29 03:00 through
2020-07-30 06:00 UTC; the recorded missing Wholesale1 files make those cycles
unusable. This explains the single 59-origin UKV gap from July 29 09:30 through
July 30 14:30. Treat it as an archive gap; do not repeatedly resubmit the
permanently missing CEDA files or interpolate UKV. Keep the same four-source
valid origins in both paired models.

The user reports that the August 2020 all-GSP UKV Zarr assembly has now
finished: 248/248 cycles were available, no cycles were missing, and the final
sparse store is 7.84 GB. August PV_Live preparation and the four-source audit
also completed: PV_Live and UKV cover all 1,488 candidate origins, RSS covers
1,487, and the four-source intersection has 1,487 origins per GSP.

Across June–August, the preliminary source masks therefore yield 4,345 of
4,416 candidate origins per GSP (98.4%). The dropped origins are eight in June,
62 in July, and one in August; July's ten missing UKV cycles account for 59
losses. These monthly counts establish a promising split candidate, subject to
satellite raster staging, actual sample-value checks, and implementing the
MIDAS model input.

This establishes **time coverage**, not training readiness for June–August.
July and August RSS imagery has now been staged for the frozen top 10 using
24x24 sampler crops. July contains 8,923/8,929 scans (six missing) in a 965 MB
store; August contains 8,928/8,929 scans (one missing) in a 975 MB store. The
MIDAS input modality and paired baseline/augmented runner are not implemented.
The current June trainer is month-specific, so actual raster-value checks and
a multi-month training runner are still needed before the plumbing pilot.

The recommended plumbing split is June train, July validation, and August test,
with an 8-hour embargo at split boundaries and one frozen common-origin list
for both models. The heldout August predictions should be exported as time
series with p10/p50/p90 beside PV_Live generation, per GSP. This is a workflow
check, not a research-grade seasonal skill estimate.

The next step is to run
`Luke-ARC/validation/check_top10_month_raster_values.py` through its Slurm
wrapper. It uses the real OCF/PVNet sampler for June, July, and August, reports
accepted origins per GSP and exports their exact timestamps. It also reports
finite-value fractions for sampled satellite, UKV, PV_Live, and solar inputs,
including examples near known July/August gaps. This is a bounded representative
value audit, not a pixel-by-pixel scan of every origin. Intersect its accepted
origin lists with the RSS/MIDAS masks before freezing the paired split. Keep
RSS outages as gaps. Do not expand beyond the frozen top 10 until the paired
pilot works; a frozen top-20/50 sensitivity cohort can follow.

`Luke-ARC/validation/build_three_month_pilot_split.py` performs this
intersection using the sampler-valid origin CSVs and copied
`midas_rss_origin_mask.csv`. It writes a provisional selected-origin CSV and
manifest for June train, July validation, and August test, purging the final
8.5 hours of June and July so adjacent splits are separated by strictly more
than the 8-hour forecast horizon. The MIDAS any-station rule remains
provisional; this is a plumbing split, not the final research split.

The two scripts provide the next audit stage:

- Run `audit_midas_rss_gsp_overlap.py` locally after the MIDAS cache and RSS
  scan audit are present. Copy its `midas_rss_origin_mask.csv` to ARC; it is a
  small timestamp/availability table and contains no raster data.
- On ARC, run `audit_ukv_pvlive_origin_masks.py` with the monthly all-GSP UKV
  store, matching top-10 PV_Live store, sampler config, copied mask, and exact
  UTC month bounds. It uses OCF's contiguous-time checks for NWP init/step
  staleness/dropout and for the full PV_Live history/forecast target window.
  RSS and MIDAS masks are joined on the same half-hour `t0` grid; no satellite
  raster needs to be staged for this check.
- The June join has passed. For the next month, prepare or confirm a PV_Live
  store for the same frozen GSP IDs, then audit July against the completed July
  all-GSP UKV store. Repeat month by month as August and later stores finish.
  This audit reads coordinates and time metadata, not raster values. Review
  per-GSP CSV masks and summaries; do not choose split dates from monthly
  averages alone.
- `Luke-ARC/data_prep/prepare_pvlive_top10_month.py --month YYYY-MM` builds
  those month stores from the existing frozen manifest. It checkpoints the
  per-GSP API responses, so an interrupted run can resume without silently
  changing the cohort. July 2020 output is under
  `$PVNET_DATA_ROOT/scaleup_2020_pvlive/2020_07/`.

## Agreed choices

- NWP source: **UKV only**; no ECMWF IFS for this run.
- Data period: ultimately 2020–2021; begin with **June 2020**.
- GSP selection for the month: **top 10 by latest PV_Live `capacity_mwp`**.
  Freeze the selected IDs, capacity values, source, and query timestamp in a
  manifest before staging data.
- First, run an **8-hour coverage and shape check** on the existing June 21–27
  GSP 199 week. This isolates the change in forecast horizon and avoids the
  cost of multi-GSP data acquisition until the full window is verified.
- UKV storage/model selection: retain all **17 mapped source variables** in
  the processed UKV store; select only `t`, `dswrf`, `dlwrf`, `hcc`, `mcc`, and
  `lcc` as model inputs for now.
- Model forecast/history: **480 / 120 minutes**.
- Forecast quantiles: **p10, p50, p90**, configured as `[0.1, 0.5, 0.9]`.
- Satellite and UKV encoders: use reference-sized encoders
  (`out_features: 256`, six Conv3D layers, 32 Conv3D channels).
- PV-site encoder: **disabled**. `include_generation_history` also remains
  false. This makes the baseline comparison easier to interpret.
- Solar azimuth/elevation: **enabled**, every 30 minutes from t0−120 to t0+480
  (21 points, inclusive).
- All timestamps are UTC. The 8-hour coverage split must purge at least eight
  hours between training targets and validation origins.

## Configuration comparison

| Setting | Repository reference | Completed simplified smoke | Agreed scale-up |
|---|---|---|---|
| Model config | `configs.example/model/late_fusion.yaml` | `Luke-ARC/configs/late_fusion_3h_smoke.yaml` | `Luke-ARC/configs/late_fusion_8h_scaleup.yaml` |
| Sampler config | `configs.example/datamodule/configuration/example_configuration.yaml` | `Luke-ARC/configs/sampler_2020_smoke.yaml` plus runner overrides | `Luke-ARC/configs/sampler_2020_8h_scaleup.yaml` |
| Period / locations | General template | 21–27 June 2020; GSP 199 | Coverage: same week/GSP; pilot: June 2020, top 10 latest-capacity GSPs |
| NWP | Example has UKV and ECMWF encoders | UKV only | UKV only |
| UKV channels | Model says 2 input channels, example sampler lists 17 | All 17 used | Store all 17; model selects six paper variables (`in_channels: 6`) |
| UKV encoder | 256 output, 6 layers, 32 channels | 128 output, 3 layers, 16 channels | 256 output, 6 layers, 32 channels |
| Satellite encoder | 256 output, 6 layers, 32 channels | 128 output, 3 layers, 16 channels | 256 output, 6 layers, 32 channels |
| Forecast / history | 480 / 120 minutes | 180 / 120 minutes | 480 / 120 minutes |
| Quantiles | Seven: .02, .1, .25, .5, .75, .9, .98 | .1, .5, .9 | .1, .5, .9 |
| PV-site encoder | Active in example | Disabled | Disabled |
| Solar position | Enabled | Enabled, to +180 minutes | Enabled, to +480 minutes |
| Training | Example model config, not a protocol | 3 CPU epochs; one-week chronological split | Provisional June train/validation/test pipeline pilot; final protocol reserved for 2020–2021 |

The repository example is a reference template, not proof of OCF's private
operational checkpoint configuration. Its UKV channel mismatch (model says 2,
sampler says 17) and -60-minute data interval versus 120-minute history need
careful reconciliation; the dedicated scale-up files explicitly align these.

## Solar position inputs

Yes, solar position is already used. The model config sets `include_sun: True`;
`PVNetDataModule`/`ocf-data-sampler` creates azimuth and elevation from the
sample time and GSP coordinates; `pvnet/models/late_fusion/late_fusion.py`
concatenates them and feeds them through a small fully connected layer. The
8-hour config asks for 21 half-hourly positions from t0−120 to t0+480. The
coverage checker verifies those shapes.

## Six selected UKV variables

The paper variables map to the CEDA/UKV data names as follows:

1. 2-metre temperature: `t`
2. downward short-wave radiation flux: `dswrf`
3. downward long-wave radiation flux: `dlwrf`
4. high cloud fraction: `hcc`
5. medium cloud fraction: `mcc`
6. low cloud fraction: `lcc`

All 17 mapped variables remain in the prepared store, so later ablations do not
need to download the GRIB source again. The sampler selects only the six above
for model input. This reduces model tensors and encoder work, but does not
reduce raw CEDA transfer because the wholesale files package fields together.

## One-week coverage workflow

The new stage is deliberately isolated from the old 3-hour smoke artifacts:

- `Luke-ARC/configs/late_fusion_8h_scaleup.yaml`
- `Luke-ARC/configs/sampler_2020_8h_scaleup.yaml`
- `Luke-ARC/data_prep/prepare_ukv_week_8h_coverage.py` and
  `Luke-ARC/data_prep/prepare_ukv_week_8h_coverage.sbatch`
- `Luke-ARC/data_prep/prepare_pvlive_week_8h.py` and
  `Luke-ARC/data_prep/prepare_pvlive_week_8h.sbatch`
- `Luke-ARC/validation/check_2020_week_8h_coverage.py` and
  `Luke-ARC/validation/check_2020_week_8h_coverage.sbatch`

UKV is rebuilt for the complete −120..+480-minute window and keeps all 17
fields. The PV_Live helper fetches the additional future target values needed
through +8 hours and requires finite effective `capacity_mwp` from the primary
or backup API; it does not silently substitute installed capacity. The checker
iterates all sampler-valid origins, verifies UKV (11×6×24×24), satellite
(7×11×24×24), generation (21), and solar (21 each) shapes, validates a batch
against the model config, and exits without training.

The checked satellite week already exists at
`$PVNET_DATA_ROOT/public_bucket_diagnostic/satellite_gsp199_20200621_week_public_sampler.zarr`.
The coverage run needs a new UKV store and PV_Live store under
`$PVNET_DATA_ROOT/scaleup_2020_june/`. The UKV job uses CEDA credentials; the
satellite archive is public; PV_Live needs no credential.

The June top-10 pilot workflow is now represented by:

- `Luke-ARC/data_prep/prepare_june_2020_top10_pvlive.py` and its Slurm wrapper: fetches
  latest available `capacity_mwp` for all GSPs, freezes the top-10 manifest,
  audits June target coverage, and writes a multi-location PV_Live Zarr.
- `Luke-ARC/data_prep/stage_satellite_june_top10.py` and its Slurm wrapper: stages June
  non-HRV scans into a shared sparse spatial box containing the selected
  24×24 patches, preserving scan gaps.
- `Luke-ARC/data_prep/prepare_ukv_june_top10.py` and its Slurm wrapper: downloads each
  UKV cycle once and writes all 17 source variables into a shared sparse box
  containing all ten 24×24 patches.
- `Luke-ARC/validation/check_june_2020_top10_coverage.py` and its Slurm wrapper: reports
  valid origins per GSP, checks representative samples across the month, and
  validates a multimodal batch without training.

Keep data, logs, and manifests under `$PVNET_DATA_ROOT`, not Git. The two raster
stores retain the top-10 patches in a common coordinate grid, with NaNs between
the patches. The bounding source reads may span a large part of Britain; their
actual spatial size and runtime are logged and should be reviewed before
planning a longer period.

## Split, scale, and evaluation

The one-week shape check is not a train/validation experiment. For the month
pilot, use a provisional chronological split with an 8-hour purge to check the
training pipeline. Agree final train/validation/test periods before any
2020–2021 skill claims; reserve a final unseen time block and report per-lead
metrics against persistence.

The successful old 3-hour smoke run validated data loading and training plumbing
only; its validation errors were worse than persistence. Its 3 CPU epochs and
metrics are not evidence of useful forecast skill. June 2020 UKV staging cost
was high (roughly 28 GB per week at the prior two-wholesale method), so measure
the one-month transfer, disk use, gaps, and runtime before planning a two-year
run.

## June train/validation/test plumbing pilot

The initial June top-10 training/evaluation runner is implemented in
`Luke-ARC/training/train_june_2020_top10.py`, submitted with
`Luke-ARC/training/train_june_2020_top10.sbatch`. It is explicitly a workflow pilot,
not the final 2020–2021 skill experiment.

The three-month runner is implemented in
`Luke-ARC/training/train_three_month_top10_pilot.py` and
`Luke-ARC/training/train_three_month_top10_pilot.sbatch`. It reads the exact
selected-origin CSV produced by `build_three_month_pilot_split.py`; it does not
reconstruct origins from continuous date ranges. June is training, July is
validation/checkpoint selection, and August is held out until training ends.
The August outputs include `test_metrics.json` and
`test_forecast_traces.csv` under
`$PVNET_DATA_ROOT/scaleup_2020_three_month/model_runs/<run-id>/`. The trace
CSV has one row per GSP, origin, and 30-minute lead, with PV_Live capacity
fraction and p10/p50/p90 forecasts. The split still uses the provisional
any-station MIDAS availability mask, so treat this as a plumbing result.

The provisional UTC origin windows are:

| Partition | First origin | Last origin |
|---|---|---|
| Train | 2020-06-01 00:00 | 2020-06-20 15:30 |
| Validation | 2020-06-21 00:00 | 2020-06-25 15:30 |
| Test | 2020-06-26 00:00 | 2020-06-30 15:30 |

The 8-hour forecast means each boundary leaves an 8.5-hour gap between the
last origin in one block and the first origin in the next. The final test
origin is limited to June 30 15:30 because the staged PV_Live data end at July
1 00:00 UTC. Validation selects the checkpoint; the test block is evaluated
once afterward and does not influence training or checkpoint selection.

Pilot training uses seed 2727831, batch size 16, at most 12 epochs, and early
stopping after 7 validation checks without at least 0.001 improvement in
`quantile_loss/val` (with a 3-epoch minimum). The reference-sized encoders,
three quantiles, six selected UKV channels, and top-10 location mapping come
from the scale-up configs and frozen manifest. Each run writes its split,
config snapshots, selected-GSP manifest, best checkpoint, and held-out test
metrics beneath
`$PVNET_DATA_ROOT/scaleup_2020_june/model_runs/`. Test metrics include pooled
and per-GSP lead-time MAE/MSE, persistence comparisons, quantile loss, and
daylight quantile coverage.

This pilot split and training schedule are provisional. The final 2020–2021
experiment still needs a longer chronological split and a protocol appropriate
for the research question.

## All-GSP reusable UKV crop benchmark

The next UKV preparation step is a one-week benchmark for every positive-ID
location in OCF's bundled UKV GSP table. It uses 32×32 UKV patches on the native
2 km grid, preserving all 17 mapped source fields while the current model
continues to read only the six agreed variables and its 24×24 crop. A shared
grid rectangle provides coordinates for the sampler, but pixels outside the
union of the saved GSP patches remain missing. No UKV patches are staged around
MIDAS sites at this point; the planned sensor-input comparison adds station GHI
observations while keeping the baseline's NWP locations fixed at GSPs.

The first pilot defaults to 21–27 June 2020. It measures the sparse-footprint
density, processed-store size, and runtime before any multi-month or two-year
acquisition. Each cycle's wholesale GRIBs are fetched once; raw downloads and
restartable per-cycle crops are shared across date-window jobs, while each
period gets its own sampler Zarr. The shared GSP-to-grid-index manifest lets
locations already included be recropped up to 32×32 without another CEDA
request. This does not provide pixels for GSPs absent from the location table
or for patches larger than the stored 32×32 neighborhoods.

## Decisions still open after the coverage check

1. Final 2020–2021 train/validation/test date blocks. A candidate is train in
   2020, validation on a late-2020 block, and final test in 2021, with an
   8-hour purge at each boundary.
2. Final 2020–2021 training protocol and HTC GPU/Slurm resources. The values
   above apply only to the June plumbing pilot.
3. The June pilot's top-10 selection is frozen in
   `top10_gsp_latest_capacity.json`. Reconfirm the capacity snapshot and IDs
   before the final 2020–2021 experiment.
4. Whether to evaluate an all-17-UKV ablation later. It is intentionally not
   part of this first model run.

## Repository map

| Purpose | Path |
|---|---|
| Reference model / sampler | `configs.example/model/late_fusion.yaml`; `configs.example/datamodule/configuration/example_configuration.yaml` |
| Local Luke-edited model / sampler | `configs/model/late_fusion.yaml`; `configs/datamodule/configuration/example_configuration.yaml` |
| Historical 3-hour HTC smoke | `Luke-ARC/configs/late_fusion_3h_smoke.yaml`; `Luke-ARC/configs/sampler_2020_smoke.yaml`; `Luke-ARC/training/run_2020_week_smoke.py` |
| New 8-hour coverage config | `Luke-ARC/configs/late_fusion_8h_scaleup.yaml`; `Luke-ARC/configs/sampler_2020_8h_scaleup.yaml` |
| New 8-hour single-GSP coverage jobs | `Luke-ARC/data_prep/prepare_ukv_week_8h_coverage.py`; `Luke-ARC/data_prep/prepare_pvlive_week_8h.py`; `Luke-ARC/validation/check_2020_week_8h_coverage.py` and matching `.sbatch` files |
| June top-10 pilot jobs | `Luke-ARC/data_prep/prepare_june_2020_top10_pvlive.py`; `Luke-ARC/data_prep/stage_satellite_june_top10.py`; `Luke-ARC/data_prep/prepare_ukv_june_top10.py`; `Luke-ARC/validation/check_june_2020_top10_coverage.py` and matching `.sbatch` files |
| All-GSP UKV reusable-crop pilot | `Luke-ARC/data_prep/prepare_ukv_all_gsps.py` and `prepare_ukv_all_gsps.sbatch` |
| June pilot analysis | `Luke-ARC/analysis/evaluate_june_2020_validation.py`; `Luke-ARC/analysis/plot_june_2020_metrics.py`; compact outputs under `Luke-ARC/results/` |
| ARC project organization | `environment/`, `data_prep/`, `validation/`, `training/`, `analysis/`, `configs/`, and `results/` under `Luke-ARC/` |
| Solar feature path | `pvnet/models/base_model.py`; `pvnet/models/late_fusion/late_fusion.py`; `pvnet/utils.py` |
