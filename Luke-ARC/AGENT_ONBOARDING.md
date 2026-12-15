# Codex handoff: PVNet on ARC

Read this first when continuing the PVNet/ARC work in a new Codex session. The
user is working from a Mac and submits jobs to Oxford's ARC HTC. Codex does not
have access to the user's ARC account or its filesystem; the user runs commands
there and shares logs and outputs back here. Do not imply that ARC jobs or files
have been inspected directly.

## Research goal

Assess whether sparse ground irradiance observations (especially MIDAS/Met
Office station measurements) add forecast value to the existing PVNet inputs:
satellite imagery and NWP. The intended comparison is a paired experiment:

1. Baseline PVNet: satellite + UKV + solar position.
2. Augmented PVNet: the same data, dates, GSPs, splits, model/training settings,
   plus sparse station irradiance.

Keep the comparison controlled. First establish a reproducible baseline and
data-overlap period; then implement the station modality and compare it against
that baseline. Do not present the short plumbing runs as evidence of forecast
skill.

## Current user-reported status

As of 15 December 2026, the user reports that the July 2020 all-GSP UKV job is
near the final Zarr assembly stage and the August job is queued. Verify those
states from the user's next update; the job IDs were not provided here. Earlier,
the July job stopped on a genuine archive gap: neither Wholesale1 nor
Wholesale2 exists at CEDA for the 2020-07-29 03:00 UTC cycle. The user also
suspected additional missing cycles on 30 July.

The local `prepare_ukv_all_gsps.py` has been updated so HTTP 404 is not retried;
it records the missing cycle in the period's `missing_cycles.csv`, skips that
cycle, and continues. The run manifest also records requested, available, and
missing cycle counts. Confirm the ARC checkout contains this version before
resubmitting any failed month. Do not assume an absent init time necessarily
causes the OCF sampler to drop every affected sample: it may select an earlier
cycle. Inspect the sampler's returned UKV data and run a coverage audit before
training on a month with missing cycles.

June 2020 all-GSP UKV preparation completed previously. The monthly sparse
sampler Zarr was about 7.4 GB; the shared 32-pixel per-cycle crop cache was
about 4.7 GB at the time. These are sparse unions of 32x32 crops around all
positive-ID GSP locations, not a dense UK-wide raster. All 17 mapped UKV
variables are retained; the current PVNet config selects six. The cycle cache
is shared between months, so do not run monthly UKV jobs concurrently: they
share raw-download and crop directories. Raw GRIBs are removed after successful
crop, while per-cycle crops remain available for restart and later assembly.

The June 2020 top-10 pilot already completed end-to-end on ARC: top-10 PV_Live
selection was frozen in a manifest; satellite, UKV, and PV_Live were aligned;
the June baseline trained and was evaluated; metrics, forecast traces, and
plots were copied to `Luke-ARC/results/`. The June experiment used a provisional
chronological split and is a workflow pilot, not the final research protocol.
Review its metrics/results README before interpreting skill.

Storage accounting on ARC has appeared inconsistent: `myquota` reported 9 GB
project use while `df` showed 28 GB used on the shared 5 TiB filesystem. A
whole-tree `du -sh "$DATA/pvnet"` was slow enough to interrupt. The user's home
quota was 6 GB of 20 GB, mostly `~/.cache/uv` (~5.9 GB); project data should live
under `$DATA/pvnet`, not home or Git. Treat `df` as filesystem-wide, not a
user/project quota report. See the ARC storage guide linked in `README.md` and
ask the project lead/ARC support for authoritative project accounting if needed.

## Agreed experiment configuration

The agreed scale-up uses UKV only (no ECMWF IFS), 120 minutes of NWP history,
480 minutes of forecast, quantiles p10/p50/p90, reference-sized satellite and
NWP encoders, solar azimuth/elevation, and no PV-site encoder. Store all 17 UKV
fields but currently select the six paper variables: `t`, `dswrf`, `dlwrf`,
`hcc`, `mcc`, `lcc`. Configs and design rationale are in
`scaleup_experiment_design.md`, `configs/late_fusion_8h_scaleup.yaml`, and
`configs/sampler_2020_8h_scaleup.yaml`.

Top 10 GSPs were chosen by latest PV_Live `capacity_mwp` for the June pilot and
frozen in its manifest. Reconsider whether that snapshot and those IDs are the
right cohort for the final multi-year comparison; do not silently refresh them
mid-experiment.

## Data-source facts and limits

- **UKV:** historical GRIB files from CEDA. Each required 3-hour init is built
  from Wholesale1 and Wholesale2. Some cycles are absent in the archive; 404s
  are permanent for that URL and should be recorded, not repeatedly retried.
  The all-GSP script stores a sparse common bounding box with NaNs between GSP
  patches, and has a shared 32x32 patch manifest/cache.
- **Satellite:** the OCF public GCS archive has 2020 and 2021 SEVIRI RSS Zarrs
  (11 non-HRV channels, nominal 5-minute scans). Use this source for historical
  staging instead of re-downloading full EUMETSAT products. The full-year
  coordinate audit has now been run locally; reports are under the ignored
  `Luke/data/to_gitignore/satellite_audit/` directory. It identifies extended
  archive outages in late Jan/early Feb 2020 and Feb/Mar and Nov/Dec 2021. For
  the main experiment, treat missing 5-minute RSS scans as gaps and use common
  valid origins; do not fill them with later imagery. The user recalls Peter
  describing current RSS latency as about 5 minutes during their 2026 meeting
  (user recollection, not independently verified). Do not add 15-minute MSG 0°
  data to the main experiment now. Consider it as a separate fallback only if
  the joint overlap audit shows RSS outages materially constrain the splits.
  EUMETSAT's historical 0° SEVIRI product is a possible source, but access,
  licensing, processing, and alignment need a small feasibility check first.
- **MIDAS hourly solar radiation:** the historical source for irradiance.
  `Luke/met-office-data/irradiance_data_availability.ipynb` inventories the
  archive and has now audited 2020–2021 station-level GHI coverage. The local
  `Luke-ARC/validation/audit_midas_rss_gsp_overlap.py` performs a preliminary
  join with RSS and the frozen top-10 pilot GSPs. Before preparing model inputs,
  verify exact irradiance field, quality flags, station metadata, time zone/DST
  handling, duplicates, and gaps. UKV/PV_Live per-origin coverage is still to
  be joined. Limit downloads to stations/years needed.
- **AWS Met Office land observations:** public and useful for a recent-week
  ingestion sanity check, but a rolling seven-day feed; it does not provide the
  2020–2021 history needed for the main experiment.
- **PV_Live:** generation target and capacity metadata. Historical
  `capacity_mwp` was temporarily missing from the primary endpoint; the
  Sheffield Solar backup endpoint worked during the pilot. The June pilot has
  a frozen GSP manifest and target store. Verify coverage and capacity values
  for every proposed period/cohort.

The original EUMETSAT Data Tailor attempt was unreliable/slow. Notebook work in
`Luke/data_tailor_diagnostic.ipynb` documents the comparison with full native
scan processing. Do not make Data Tailor a prerequisite for the historical
scale-up.

## Immediate work plan

1. **Keep monthly UKV jobs sequential.** The user reports July finished and
   August is running. After August, inspect `missing_cycles.csv`,
   `run_manifest.json`, final Zarr existence/size, and crop-cache progress.
2. **Complete the MIDAS 2020–2021 audit locally.** Continue the existing notebook:
   summarize usable hourly GHI by station and month, QC pass rates, longest
   gaps, and overlap with PV_Live/model sample times. Identify which stations
   are useful for the selected GSPs. Keep the AWS check separate as a recent
   ingestion demonstration.
3. **Join data availability before choosing dates.** Combine hourly MIDAS
   station QC/coverage with RSS usable origins and actual UKV/PV_Live coverage
   for the fixed GSP cohort. Choose common periods and split boundaries only
   from those summaries, with at least an 8-hour forecast embargo. The RSS
   audit script is `Luke-ARC/validation/audit_satellite_time_coverage.py`.
   The June four-source join is complete (1,432/1,440 origins per GSP). For
   July, prepare the frozen-cohort PV_Live store with
   `Luke-ARC/data_prep/prepare_pvlive_top10_month.py --month 2020-07`, then run
   `Luke-ARC/validation/audit_ukv_pvlive_origin_masks.py` against July's UKV
   store. Repeat by month as the remaining UKV stores finish.
4. **Stage a bounded RSS crop pilot only after dates/cohort are confirmed.**
   Match UKV's all-GSP
   sparse footprint and 32x32 buffer, keep the 11 channels and native satellite
   grid/coordinates, checkpoint in bounded batches, preserve missing scans,
   and record a run manifest. Start with one month and measure read time/storage
   before launching two years. The satellite grid differs from UKV's grid; do
   not pretend they are pixel-aligned.
5. **Keep 15-minute MSG as a contingency.** Do not include MSG in the paired
   baseline/irradiance experiment now. If the common-period audit shows RSS
   gaps make the proposed temporal split infeasible, first verify EUMETSAT
   access/licensing and process a short 0° MSG sample as a separate sensitivity
   pipeline. Never interpolate across origins using imagery unavailable at the
   stated forecast issue time.
6. **Run a matched longer baseline first**, then the sparse-irradiance model on
   the exact same origins and splits. Track per-lead and per-GSP MAE/MSE,
   quantile loss and calibration, and meaningful baseline comparisons. Save
   compact metrics/figures in Git; keep raw stores/checkpoints under `$DATA`.

Practical suggestion while the UKV jobs run: prioritize the MIDAS 2021 overlap
audit and the full-year satellite time-index audit. In parallel, specify the
satellite staging script, but do not launch a very large transfer until a
one-month pilot demonstrates its actual I/O and storage cost. UKV source
downloads are the long pole; after the monthly stages, the shared cycle cache
should make reassembly/re-cropping for already-included GSPs much cheaper.

## Key files to read first

1. `Luke-ARC/README.md` — ARC setup and operational commands.
2. `Luke-ARC/scaleup_experiment_design.md` — assumptions, configs, split status,
   and remaining experiment decisions.
3. `Luke-ARC/data_prep/prepare_ukv_all_gsps.py` and `.sbatch` — all-GSP UKV
   download, crop cache, 404 handling, missing-cycle report, and Zarr assembly.
4. `Luke-ARC/validation/check_june_2020_top10_coverage.py` — example of the
   multimodal sampler coverage audit.
5. `Luke-ARC/training/train_june_2020_top10.py` — completed June pilot runner.
6. `Luke-ARC/results/june_2020_top10_8h_20261204T110628Z/README.md` and the
   metrics/trace notebooks under `Luke-ARC/analysis/` — existing pilot output.
7. `Luke/met-office-data/irradiance_data_availability.ipynb` — AWS/MIDAS
   availability work; inspect outputs and notebook code before extending it.
8. `Luke/sat_testing.ipynb` and `Luke/data_tailor_diagnostic.ipynb` — prior
   satellite archive, crop, preview, and Data Tailor investigation.
9. `pvnet/models/late_fusion/late_fusion.py`, `pvnet/datamodule.py`, and
   `configs.example/model/late_fusion.yaml` — model/input behavior and baseline
   reference.

## ARC operating rules

- ARC is remote; the user's repo is cloned under `$HOME/src/PVNet`, but large
  data belongs under `$DATA/pvnet` (typically `/data/engs-battery-health/mans5211/pvnet`).
- Submit long data-prep/training work with the `.sbatch` wrappers on HTC, not
  from login or the NoMachine graphical Jupyter kernel. Logs are created in the
  submit directory unless the wrapper says otherwise.
- Typical checks:

  ```bash
  squeue -u "$USER"
  sacct -j <job-id> --format=JobID,JobName,State,Elapsed,ExitCode
  tail -n 60 pvnet-ukv-all-gsp-<job-id>.out
  myquota
  ```

- Load the Python 3.12 module and activate the persistent environment for
  commands/jobs as documented in `README.md`. `uv` is installed under the
  project's `venvs/uv-tools`; shell modules may not persist after reconnect.
- Never place CEDA bearer tokens in notebooks, source, batch scripts, Git, or
  pasted logs. Export them only in the submitting shell and unset them after
  submission; avoid echoing token values.
- If a job fails, preserve its log, job ID, and existing cycle crops. The UKV
  script is restartable; do not delete a period Zarr or shared crop cache
  without checking its contents and whether another queued job uses it.
