*(This was written entirely by Codex, on 23 Nov 2026, prompted by Luke)*
- edited on 2 Dec 2026 by Codex

# PVNet on Oxford ARC HTC

For a fresh Codex session, start with [`AGENT_ONBOARDING.md`](AGENT_ONBOARDING.md)
for the research objective, current run status, decisions, and recommended next steps.

This directory contains the ARC workflow, grouped by purpose:

- `environment/`: environment and GPU preflight
- `data_prep/`: PV_Live, satellite, and UKV preparation jobs
- `validation/`: input coverage and shape checks
- `training/`: training runners and Slurm jobs
- `analysis/`: post-hoc metrics and plotting tools
- `configs/`: tracked sampler and model configs
- `results/`: compact reviewed metrics and figures only

Raw data, intermediate crops, and model checkpoints remain under `$DATA` on
ARC, not in this Git repository.

## Planned first run

1. Push the code and notebook changes from the Mac, then clone/pull the repository on ARC. No local satellite or UKV data needs to be uploaded.
2. Connect to `htc-login.arc.ox.ac.uk` (through `gateway.arc.ox.ac.uk` when off the Oxford network) and use SLURM for compute. Login nodes are for light file operations and job submission only.
3. Start an interactive HTC allocation for environment setup and small checks. From the HTC login node:

   ```bash
   module load cluster/htc
   srun -p interactive --pty /bin/bash
   ```

   In that allocated shell, inspect available Python modules with `module avail Python` and choose Python 3.12 if available; PVNet supports Python 3.11–3.13 and the current smoke-test environment was Python 3.12.
4. Set persistent ARC paths. Replace `<project-data-path>` with the `$DATA` path ARC reports for your project:

   ```bash
   export PVNET_DATA_ROOT="<project-data-path>/pvnet"
   export PVNET_VENV="$PVNET_DATA_ROOT/venvs/pvnet-smoke"
   mkdir -p "$PVNET_DATA_ROOT"
   ```

5. From the repository root, install the locked PVNet environment plus the packages used by the satellite and UKV diagnostics:

   ```bash
   UV_PROJECT_ENVIRONMENT="$PVNET_VENV" uv sync --locked --no-default-groups --group arc-smoke
   ```

   `uv.lock` pins the repository dependency set. Project dependencies include `pyarrow` for compact MIDAS feature tables. The `arc-smoke` group adds `cfgrib`, `eccodes`, `gcsfs`, `ocf-blosc2`, and `ipykernel`, at versions exercised by the current local smoke test. The GPU preflight below will tell us whether the locked PyTorch build works with ARC's driver and GPU; if it does not, adjust the environment based on the error and ARC's supported software rather than guessing a CUDA build now.

   If using ARC's Jupyter application, register this environment as a notebook kernel:

   ```bash
   "$PVNET_VENV/bin/python" -m ipykernel install --user --name pvnet-htc --display-name "PVNet (HTC)"
   ```

6. From the repository root, run the small HTC GPU preflight:

   ```bash
   cd "$HOME/src/PVNet"
   sbatch Luke-ARC/environment/gpu_environment_check.sbatch
   ```

   Check the resulting `pvnet-envcheck-<job-id>.out`. It checks imports and whether PyTorch can see and use the allocated GPU. It does not download data or run training.

## Run the notebook without copying data from the Mac

After the environment preflight succeeds, return to a compute allocation before doing data work. The main notebook is `Luke/pvnet_2020_model_smoke_test.ipynb`. Its data root is controlled by `PVNET_DATA_ROOT`; if unset on the Mac, it retains the existing `Luke/data/to_gitignore` default.

Existing notebook outputs are preserved from the Mac run, so any `/Users/...` paths in those saved outputs are historical; the code itself now uses repo-relative configs and `PVNET_DATA_ROOT` for data.

The notebook's pre-staged, single-sample shortcut is optional. When those stores are absent, it skips that shortcut and continues to the week workflow. Before running the notebook top-to-bottom on a clean ARC data area, download the one UKV grid pilot file it needs to derive the 24×24 crop:

```bash
cd <repo-root>
export PVNET_DATA_ROOT="<project-data-path>/pvnet"
export PVNET_VENV="<project-data-path>/pvnet/venvs/pvnet-smoke"
source "$PVNET_VENV/bin/activate"
python Luke-ARC/data_prep/download_ukv_pilot.py
```

The script prompts for a CEDA bearer token without echoing it unless `CEDA_TOKEN` is already set in the shell. It writes only to `$PVNET_DATA_ROOT/public_bucket_diagnostic/ukv_20200621_06/`. Do not put credentials in the notebook, a job script, or Git.

For training on an allocated HTC GPU, set `PVNET_ACCELERATOR=gpu` in the environment used to launch the notebook kernel. The notebook keeps `cpu` as its default so it continues to work on the Mac. The model-training cell is still a short three-epoch smoke test, not a production training job.

The first one-week data-preparation run may take longer than an interactive allocation. We should use notebook cells for exploration, coverage checks, and plots, then move long or restartable downloads and training into Python entry points submitted with `sbatch` before scaling to two years and ten GSPs. The notebook remains the readable workflow and diagnostic record; scripts will make long jobs restartable and scheduler-friendly.

## Prepare the June 2020 UKV week on HTC

`prepare_ukv_week.py` is the batch version of the notebook's UKV week-download/crop cell. It derives the UKV time window from the model config (currently 120 minutes of history plus 120 minutes of forecast), downloads the 56 required forecast cycles (Wholesale 1 and 2; 112 GRIBs total), crops all 17 channels to the GSP 199 24×24 grid, and writes a separately named, aligned sampler Zarr to:

```text
$PVNET_DATA_ROOT/public_bucket_diagnostic/ukv_gsp199_20200621_week_h120_f120_sampler.zarr
```

It checkpoints each cycle as a compressed NetCDF crop under the matching `_h120_f120_cycles` directory, resumes from those crops and `.part` downloads after interruption, and deletes each raw GRIB only after its crop succeeds. The estimated source transfer is about 28 GB. The job uses HTC's `medium` partition for up to 24 hours and needs no GPU. A rerun after interruption reuses only these correctly aligned cycle crops and removes an incomplete temporary Zarr before rebuilding it. The script refuses to overwrite an existing final Zarr. The existing HTC store named `ukv_gsp199_20200621_week_sampler.zarr` was cropped from the wrong one-hour-offset window; do not use that HTC copy. The separately checked Mac store with that legacy filename is valid and can be selected explicitly with `PVNET_UKV_WEEK_STORE` for local runs.

From the repository root on an HTC login node, load the same Python module used for the environment and set persistent paths. Pass the CEDA token through the environment without placing it in shell history or a script:

```bash
cd "$HOME/src/PVNet"
module load Python/3.12.3-GCCcore-13.3.0
export PVNET_DATA_ROOT="$DATA/pvnet"
export PVNET_VENV="$PVNET_DATA_ROOT/venvs/pvnet-smoke"
read -r -s -p "CEDA bearer token: " CEDA_TOKEN
printf '\n'
export CEDA_TOKEN
sbatch --export=ALL Luke-ARC/data_prep/prepare_ukv_week.sbatch
unset CEDA_TOKEN
```

Monitor the job and read its log with:

```bash
squeue -u "$USER"
tail -f pvnet-ukv-week-<job-id>.out
sacct -j <job-id> --format=JobID,State,Elapsed,ExitCode
```

When it completes, verify that the final Zarr exists under `$PVNET_DATA_ROOT`. Do not run the notebook's UKV download cell as well; it would target the same outputs.

## Stage the June 2020 satellite week on HTC

`stage_satellite_week.py` is the batch version of the notebook's satellite staging cell. It reads the public 2020 non-HRV archive anonymously, keeps the required 5-minute scans for June 20 23:30 through June 27 23:30 UTC, crops 11 configured channels to the same 24×24 GSP 199 grid, and writes:

```text
$PVNET_DATA_ROOT/public_bucket_diagnostic/satellite_gsp199_20200621_week_public_sampler.zarr
```

The eight missing scans found by the section 5a audit remain gaps; the worker does not fill or interpolate them. It saves 60-frame checkpoint Zarrs under `satellite_gsp199_20200621_week_parts/`, validates and reuses finished batches after interruption, and removes incomplete `.staging` stores before retrying. It writes the array in `(time, channel, x, y)` order expected by the PVNet sampler and checks the time coordinate, channel count, crop size, and—if available—the same spatial grid as the previously validated GSP 199 sample. If it finds a checkpoint from the first attempt in the old channel-last order, it replaces that checkpoint and recomputes it. This is a public bucket, so **no gcloud or CEDA token is needed**. The HTC `medium` batch job requests up to 24 hours and no GPU.

Submit from the PVNet repository on an HTC login node. The notebook kernel previously reported `nx-tsn01` with no `SLURM_JOB_ID`; do not run this multi-batch archive read in that NoMachine kernel.

```bash
cd "$HOME/src/PVNet"
module load Python/3.12.3-GCCcore-13.3.0
export PVNET_DATA_ROOT="$DATA/pvnet"
export PVNET_VENV="$PVNET_DATA_ROOT/venvs/pvnet-smoke"
sbatch --export=ALL Luke-ARC/data_prep/stage_satellite_week.sbatch
```

Check progress and completion using the job ID printed by `sbatch`:

```bash
squeue -j <job-id>
tail -f pvnet-sat-week-<job-id>.out
sacct -j <job-id> --format=JobID,State,Elapsed,ExitCode
find "$PVNET_DATA_ROOT/public_bucket_diagnostic/satellite_gsp199_20200621_week_parts" \
  -maxdepth 1 -type d -name 'batch_*.zarr' | wc -l
```

Expect 34 batch checkpoints and a final log line reporting a validated `(2009, 11, 24, 24)` satellite store. After the job completes, return to the notebook and continue at section 9 (dataset alignment and coverage); section 7 has already produced the PV_Live store. Do not run the notebook's satellite staging cell as well.

## Validate the week inputs and run the training smoke test on HTC

`run_2020_week_smoke.py` reproduces notebook sections 9 and 10 without depending on notebook kernel state. It verifies the final satellite, UKV, and PV_Live stores; recomputes OCF's satellite-continuity sample starts and the 80/20 chronological split; purges train origins whose 3-hour target reaches the validation boundary; configures `PVNetDataModule`; checks a real multimodal batch against the model config; and runs three CPU epochs. Its satellite-only split audit expects 259 train and 66 validation origins, with 5 starts dropped because of the 8 missing satellite scans and 6 starts purged at the forecast boundary. The full sampler may then exclude additional origins if any other input is unavailable; it reports these timestamps by source and proceeds with the remaining samples as long as the split stays chronological and nonempty. A timestamped metrics JSON is written under `public_bucket_diagnostic/`. No model checkpoint is saved. This is a pipeline smoke test, not a forecast-skill evaluation.

The runner uses the corrected `_h120_f120` UKV store by default. To use the already-built Mac store for a local repeat, set `PVNET_UKV_WEEK_STORE` to its full path; that local store has already been checked to provide five UKV steps for every sample, for example:

```bash
export PVNET_UKV_WEEK_STORE="$PWD/Luke/data/to_gitignore/public_bucket_diagnostic/ukv_gsp199_20200621_week_sampler.zarr"
```

Submit this after the satellite staging job succeeds, from the HTC login node:

```bash
cd "$HOME/src/PVNet"
module load Python/3.12.3-GCCcore-13.3.0
export PVNET_DATA_ROOT="$DATA/pvnet"
export PVNET_VENV="$PVNET_DATA_ROOT/venvs/pvnet-smoke"
sbatch --export=ALL Luke-ARC/training/run_2020_week_smoke.sbatch
```

Check the job with `squeue -j <job-id>`, `tail -n 40 pvnet-week-smoke-<job-id>.out`, and `sacct -j <job-id> --format=JobID,State,Elapsed,ExitCode`. The job uses HTC's `medium` partition, four CPU cores, 32 GB memory, and no GPU. Review the batch log and metrics JSON before treating the smoke test as complete. Notebook sections 9 and 10 remain useful for interactive inspection, but run them only from an HTC compute allocation—not the `nx-tsn01` kernel.

## Check the full 8-hour input window before scaling up

This is a separate, no-training check for the agreed 8-hour configuration. It
reuses the already staged GSP 199 satellite week, creates a new UKV store with
all 17 source fields across the full −120 to +480 minute window, and fetches
PV_Live targets through the end of that forecast window. The sampler/model use
only the six paper UKV fields: `t`, `dswrf`, `dlwrf`, `hcc`, `mcc`, and `lcc`.
The prior 3-hour stores and smoke scripts are not overwritten.

Push/pull the new repository files first. On HTC, from the PVNet repository
root, load the environment and set the persistent paths:

```bash
cd "$HOME/src/PVNet"
module load Python/3.12.3-GCCcore-13.3.0
export PVNET_DATA_ROOT="$DATA/pvnet"
export PVNET_VENV="$PVNET_DATA_ROOT/venvs/pvnet-smoke"
```

Submit the PV_Live target fetch and UKV preparation as separate jobs:

```bash
sbatch Luke-ARC/data_prep/prepare_pvlive_week_8h.sbatch
read -r -s -p "CEDA bearer token: " CEDA_TOKEN
printf '\n'
export CEDA_TOKEN
sbatch --export=ALL Luke-ARC/data_prep/prepare_ukv_week_8h_coverage.sbatch
unset CEDA_TOKEN
```

The satellite data are already staged, so do not rerun the old satellite
stager. Monitor the jobs with `squeue -u "$USER"`, then inspect
`pvnet-pvlive-8h-<job-id>.out` and `pvnet-ukv-8h-check-<job-id>.out`. Wait for
both to complete before submitting the shape checker:

```bash
sacct -j <job-id> --format=JobID,State,Elapsed,ExitCode
sbatch Luke-ARC/validation/check_2020_week_8h_coverage.sbatch
```

Check `pvnet-8h-coverage-<job-id>.out` and confirm it reports the expected
UKV `(11, 6, 24, 24)`, satellite `(7, 11, 24, 24)`, generation `(21,)`, and
solar `(21,)` sequences, followed by “PVNet multimodal batch validation passed;
no training was run.” If it fails, send back that log and the `sacct` state;
do not start the month acquisition yet.

The UKV job requires a CEDA bearer token and reads the existing grid pilot at
`$PVNET_DATA_ROOT/public_bucket_diagnostic/ukv_20200621_06/`. If the job says
that pilot GRIB is missing, stop and report the exact path rather than
redownloading anything. All newly generated stores go under
`$PVNET_DATA_ROOT/scaleup_2020_june/`.

## Prepare the June 2020 top-10 GSP pilot

After the one-week coverage check has passed, start with the latest-capacity
selection and PV_Live coverage job:

```bash
sbatch Luke-ARC/data_prep/prepare_june_2020_top10_pvlive.sbatch
```

It queries effective `capacity_mwp`, freezes the selected ten and query times
in `top10_gsp_latest_capacity.json`, saves the full rank table as
`gsp_capacity_ranking_latest.csv`, checks June 2020 target coverage, and writes
the multi-location PV_Live Zarr. Review the selected IDs and
`top10_pvlive_june_2020_coverage.csv` before spending time on raster downloads.
If the job stops after writing the manifest, rerunning it reuses that frozen
selection rather than silently choosing a new top 10.
During ranking, completed per-GSP lookups are checkpointed in
`gsp_capacity_ranking_progress.json` and the partial CSV is updated. If one or
more endpoints fail, rerun the same job: it retries only unresolved GSPs using
the original ranking snapshot time. Do not proceed to raster staging until all
334 non-national GSPs have a capacity result and the top-10 manifest is written.

Once the ranking/target outputs are satisfactory, stage satellite and UKV from
the repository root. The satellite source is public. UKV needs a CEDA bearer
token; the script reuses the already-downloaded UKV grid pilot and downloads
each June forecast cycle once, then creates 24×24 patches for all ten GSPs.
The stored UKV raster keeps all 17 variables; the model sampler uses six.

```bash
sbatch Luke-ARC/data_prep/stage_satellite_june_top10.sbatch
read -r -s -p "CEDA bearer token: " CEDA_TOKEN
printf '\n'
export CEDA_TOKEN
sbatch --export=ALL Luke-ARC/data_prep/prepare_ukv_june_top10.sbatch
unset CEDA_TOKEN
```

Both jobs checkpoint their work and can be resubmitted after interruption; the
satellite checkpoints are in `satellite_top10_june_2020_parts/` and UKV cycle
crops are in `ukv_top10_june_2020_h120_f480_cycles/`. UKV input is much larger
than the satellite archive reads, so expect a substantial transfer and monitor
the logs. Final UKV assembly reads the cycle crops in Dask-backed chunks to
keep memory bounded. If assembly is interrupted after all 240 crops are
written, resubmitting the same job reuses those crops and retries only the
sampler-Zarr assembly. Submit the sampler coverage check only after the three
final stores exist:

```bash
sbatch Luke-ARC/validation/check_june_2020_top10_coverage.sbatch
```

The coverage checker reports retained origins per GSP, checks representative
samples from the start, middle, and end for each GSP, validates a multimodal
batch against the 8-hour model config, and does not train. Its JSON report is
`top10_june_2020_sampler_coverage.json`. Review that report and storage/runtime
before setting a month-long training protocol.

### Train and test the June top-10 plumbing pilot

After the UKV job is complete and the top-10 coverage checker has passed, the
pilot runner trains on the first part of June, selects a checkpoint using the
middle validation block, and evaluates the final block once as held-out test
data. The UTC origin periods are recorded in
`scaleup_experiment_design.md`; each boundary has an 8.5-hour gap so an
8-hour training target window cannot reach into the next partition. This is a
short pipeline pilot, not a final forecast-skill result. It uses the frozen
top-10 GSP manifest and the reference-sized encoder config.

From the repository root on the HTC login node, after the UKV and coverage
jobs finish successfully:

```bash
cd "$HOME/src/PVNet"
module load Python/3.12.3-GCCcore-13.3.0
export PVNET_DATA_ROOT="$DATA/pvnet"
export PVNET_VENV="$PVNET_DATA_ROOT/venvs/pvnet-smoke"
sbatch Luke-ARC/training/train_june_2020_top10.sbatch
```

The job requests one GPU, four CPUs, and 48 GB memory on `medium`. It writes a
timestamped run directory under
`$PVNET_DATA_ROOT/scaleup_2020_june/model_runs/` with config snapshots, the
frozen GSP manifest, best validation checkpoint, run metadata, and
`test_metrics.json`. Monitor it with:

```bash
squeue -j <job-id>
tail -f pvnet-june-pilot-<job-id>.out
sacct -j <job-id> --format=JobID,State,Elapsed,ExitCode
```

The test report includes pooled and per-GSP MAE/MSE by forecast lead,
persistence baselines, quantile loss, and daylight quantile coverage. If the
HTC `medium` partition rejects GPU requests, do not remove the GPU request and
silently run the full pilot on CPU; send back the scheduler error so the
partition/resource request can be adjusted.

### Re-evaluate validation and make local figures

The training run saved per-lead test metrics. To get matching per-lead
validation metrics without repeating training, run the post-hoc evaluator on
ARC using the saved best checkpoint:

```bash
cd "$HOME/src/PVNet"
module load Python/3.12.3-GCCcore-13.3.0
export PVNET_DATA_ROOT="$DATA/pvnet"
export PVNET_VENV="$PVNET_DATA_ROOT/venvs/pvnet-smoke"
export PVNET_RUN_DIR="$PVNET_DATA_ROOT/scaleup_2020_june/model_runs/june_2020_top10_8h_20261204T110628Z"
sbatch --export=ALL Luke-ARC/analysis/evaluate_june_2020_validation.sbatch
```

Check the evaluator log and Slurm exit status. It writes
`validation_metrics.json` beside the existing `test_metrics.json`. From your
Mac Terminal, copy just those compact reports and the GSP-name manifest into
the tracked results folder (replace the SSH destination with the same ARC
login host or alias you normally use):

```bash
RESULTS="Luke-ARC/results/june_2020_top10_8h_20261204T110628Z"
mkdir -p "$RESULTS"
REMOTE="mans5211@htc-login.arc.ox.ac.uk:/data/engs-battery-health/mans5211/pvnet/scaleup_2020_june/model_runs/june_2020_top10_8h_20261204T110628Z"
scp "$REMOTE/test_metrics.json" "$RESULTS/"
scp "$REMOTE/validation_metrics.json" "$RESULTS/"
scp "$REMOTE/top10_gsp_manifest.json" "$RESULTS/"
```

If you connect through an SSH gateway, use the same SSH alias or `ProxyJump`
configuration as your normal ARC connection. Then, from the Mac repository
root, render four figures (overall and per-GSP for both validation and test)
and the tidy lead-time CSV:

```bash
.venv/bin/python Luke-ARC/analysis/plot_june_2020_metrics.py "$RESULTS"
```

The figures compare p50 MAE with persistence for validation and test. Each
shows the equal-weight mean across GSPs alongside individual GSP curves. The
compact reports and figures are intentionally trackable here; the much larger
data stores and checkpoint stay under `$DATA`.

### Export forecast traces and plot PV_Live comparisons

To inspect individual forecasts, export validation and test traces from the
same saved best-validation checkpoint. This does not retrain the model. The
export job uses CPU, so it avoids CUDA/GPU architecture compatibility issues.
After pulling the code on ARC, submit:

```bash
cd "$HOME/src/PVNet"
module load Python/3.12.3-GCCcore-13.3.0
export PVNET_DATA_ROOT="$DATA/pvnet"
export PVNET_VENV="$PVNET_DATA_ROOT/venvs/pvnet-smoke"
export PVNET_RUN_DIR="$PVNET_DATA_ROOT/scaleup_2020_june/model_runs/june_2020_top10_8h_20261204T110628Z"
sbatch --export=ALL Luke-ARC/analysis/export_june_2020_forecasts.sbatch
```

The job writes `forecast_traces.csv` and `forecast_traces_metadata.json` into
the run directory. Each row is one GSP, forecast origin, and lead. The target
and forecasts are in generation divided by the time-varying `capacity_mwp`
(capacity fraction), matching the PVNet sampler/model scale; they are not MW.
The export includes both validation and test origins and is expected to be a
small tabular file compared with the underlying raster stores.

Copy the two exports to the local results folder from your Mac Terminal:

```bash
RESULTS="Luke-ARC/results/june_2020_top10_8h_20261204T110628Z"
REMOTE="mans5211@htc-login.arc.ox.ac.uk:/data/engs-battery-health/mans5211/pvnet/scaleup_2020_june/model_runs/june_2020_top10_8h_20261204T110628Z"
scp "$REMOTE/forecast_traces.csv" "$RESULTS/"
scp "$REMOTE/forecast_traces_metadata.json" "$RESULTS/"
```

Open `Luke-ARC/analysis/visualise_june_2020_forecast_traces.ipynb` locally and
run all cells. The first plot cell lets you choose a GSP, test time window,
and forecast origins; the remaining cells plot daylight p10–p90 coverage and
interval width by lead and GSP. The notebook saves its figures beside the
copied metrics. It needs only the local Python plotting dependencies, not the
ARC environment or full input stores.

## One-week all-GSP UKV reusable-crop pilot

`data_prep/prepare_ukv_all_gsps.py` is a restartable first benchmark for
preparing UKV around every positive-ID GSP in OCF's bundled UKV location table.
It defaults to 21–27 June 2020 (UTC), the same week already used for the
single-GSP pipeline check. It downloads each 3-hour cycle's Wholesale 1 and 2
once, retains all 17 mapped source variables, and saves a sparse union of
32×32-pixel patches at every GSP location. The current model still selects
only the six agreed UKV variables and its 24×24 crop can be taken from this
buffered store. The rest of the rectangle spanning Great Britain is left as
missing values; this is not a dense GB raster. GSP ID 0, the aggregate entry,
is excluded.

The default week needs 56 cycles / 112 GRIB files, roughly 28 GB of source
transfer based on the files used in the earlier pilot. Actual sizes and total
runtime will be reported in the job log. The first all-GSP run benchmarks both
the retained-grid fraction and the final Zarr size before any two-year job is
submitted. It does not train a model or fetch PV_Live or satellite data.

The pilot writes a period-specific sampler store alongside shared caches:

```text
$PVNET_DATA_ROOT/scaleup_2020_2021_ukv_all_gsps/
  gsp_patch_manifest_32px.csv
  raw/
  cycles_32px/
  20200621T0000Z_20200628T0000Z/
    ukv_all_gsps_32px_h120_f480_sampler.zarr/
    run_manifest.json
```

`gsp_patch_manifest_32px.csv` records locations and exact crop indices; the
period's `run_manifest.json` records fields, spatial footprint, and output
size. Cycle crops and unfinished raw downloads are shared across periods, so
adjacent monthly jobs reuse UKV source files instead of downloading the same
cycle again. Each monthly sampler Zarr may repeat the few boundary cycles it
needs. Completed cycle crops are reused after interruption; downloaded GRIBs
are deleted only once their crop has been saved. The final Zarr is never
overwritten. Keep the shared cycle cache with its GSP location manifest: its
saved footprints support re-cropping any included GSP at up to 32×32. A GSP
outside the bundled location table or a patch larger than 32×32 needs a new
source-processing pass.

Run date-window jobs sequentially: they intentionally share the cycle-crop and
partial-download directories, and simultaneous overlapping jobs could write
the same cycle checkpoint at once.

Push these files, pull them on HTC, then submit from the PVNet repository root:

```bash
cd "$HOME/src/PVNet"
module load Python/3.12.3-GCCcore-13.3.0
export PVNET_DATA_ROOT="$DATA/pvnet"
export PVNET_VENV="$PVNET_DATA_ROOT/venvs/pvnet-smoke"
read -r -s -p "CEDA bearer token: " CEDA_TOKEN
printf '\n'
export CEDA_TOKEN
sbatch --export=ALL Luke-ARC/data_prep/prepare_ukv_all_gsps.sbatch
unset CEDA_TOKEN
```

The default is the one-week benchmark. It re-downloads that week's UKV cycles
for the all-GSP crops; the earlier top-10 cycle crops cannot supply pixels for
the additional GSPs, and their raw GRIBs were removed after processing. For
another period, set
`UKV_START_UTC` and `UKV_END_UTC` as UTC ISO timestamps before `sbatch`; the
end is exclusive. Submit month-sized periods as separate jobs after reviewing
the pilot's storage and runtime. Follow progress with
`tail -f pvnet-ukv-all-gsp-<job-id>.out` and check final status with `sacct`.

## Storage and transfer

- Keep source code in the Git checkout; keep persistent datasets, crops, logs, and checkpoints under `$DATA`.
- `$HOME` is quota-limited. `$SCRATCH` and `$TMPDIR` are temporary and are removed when a job ends; copy outputs you need to `$DATA` before then.
- Prefer downloading source data directly on ARC and cropping it there. If an ARC source endpoint is unavailable, transfer only the small derived pilot store needed for diagnosis, not the raw multi-week source data.
- The existing notebook uses absolute paths only for repo-relative configuration files; data paths are rooted at `PVNET_DATA_ROOT`.

## Feedback loop

I cannot connect to ARC or inspect its filesystem. After each stage, send back the command you ran, the job output/error (for batch jobs, the `.out` file and `sacct -j <job-id> --format=JobID,State,Elapsed,ExitCode`), plus `module list` and Python/PyTorch version details when diagnosing the environment. Never include CEDA tokens or passwords.
