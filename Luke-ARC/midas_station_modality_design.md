# MIDAS station input modality: design and pilot plan

**Status:** first masked set-encoder implementation added; ARC smoke run remains
**Scope:** extend the paired June-train / July-validation / August-test pilot
without changing the satellite + UKV baseline path.

## Objective and controlled comparison

Measure whether historical ground-station global horizontal irradiance (GHI)
adds value to the current satellite + UKV + solar-position model. The baseline
and augmented run must use the same GSPs, exact origin rows, targets, split
boundaries, seed, optimizer, maximum epochs, early stopping rule, and baseline
architecture. The only intended difference is the MIDAS input branch. Keep
the current baseline config and runner intact; add a separate config and
runner mode (or an explicit modality flag whose default is off).

The June/July/August experiment is a plumbing and feasibility pilot. In
particular, the current three-month baseline's provisional MIDAS availability
mask means “some station has a recent record”; it does not mean every origin
has a useful station observation for each GSP. Before training, build and
inspect actual per-origin station tensors and report their coverage and
distance summaries. Station distance is descriptive and is not an eligibility
cutoff.

## Decisions to freeze before producing model inputs

### 1. Observation field, units, and time support

- Start with `glbl_irad_amt`, the MIDAS hourly global irradiation amount.
- Preserve source units (catalogue describes kJ/m² per reporting interval) in
  the auditable feature file. Convert a one-hour accumulation to hourly-mean
  W/m² by dividing by 3.6 only after confirming the interval semantics. Fit
  any centering/scaling on the training split only and store those constants.
- Treat the row timestamp as an interval boundary only after confirming the
  MIDAS guide's definition of `ob_end_time`. Do not label an end-time join
  “available at t0” by itself.
- For operationally valid features, an observation is eligible only when its
  release/availability time is at or before `t0`. Candidate release field is
  `meto_stmp_time`; verify its meaning and timezone in the guide. Add a
  conservative processing latency if that timestamp is not the true public
  availability time. Never use a record released after the forecast origin.
- MIDAS timestamps in the cached CSV appear timezone-naive. Verify whether
  they represent UTC, GMT, or local civil time and whether DST is represented
  in the hourly sequence. Resolve to UTC once, explicitly, before joining.

### 2. QC and duplicates

- Existing audits select the highest listed `qc-version`, `version_num == 1`,
  and `ob_hour_count == 1`. Keep those as archive/version/interval filters.
- The per-variable `glbl_irad_amt_q` code is not yet interpreted. A cached
  Lerwick sample contains mostly `6` with record status `1011`, and some
  `6006` with status `1022`; non-null values exist under both. These examples
  do not establish the code meanings. Confirm the CEDA data guide's QC
  categories and agree which codes are eligible before training.
- Retain raw QC, record-status, version, interval length, observation time,
  and release timestamp in the materialized data. Do not silently turn
  suspect values into valid inputs. Report sensitivity if multiple QC classes
  are plausible.
- Resolve duplicate station/interval records deterministically using the
  highest archive QC version and latest `meto_stmp_time`, preserving duplicate
  counts in the audit.

### 3. Missing data and station cohort

- Freeze a station metadata table with stable station ID, coordinates, and
  any relevant instrument/site metadata. Validate coordinate joins and
  duplicate station metadata.
- Use all stations passing the agreed QC and temporal eligibility rules;
  do not impose a radius or nearest-station hard cutoff. Distances to the GSP
  reference point can be reported and used as input features/diagnostics.
- Represent missing observations explicitly with masks and counts. Never
  encode missing as zero irradiance. Keep nighttime zero as a valid measured
  value.
- The primary paired comparison should use exactly the baseline's origins,
  even if an origin has no currently eligible MIDAS observation. Use a
  learned/masked missing representation so sample selection does not change
  between models. Report MIDAS availability by split and GSP.
- If the chosen model cannot represent an all-missing station set safely,
  either add an explicit null token/mask or define a common MIDAS-covered
  subset and rerun the baseline on that same subset. Do not compare runs on
  different origins.

### 4. As-of history and age

- A simple first input is the latest eligible observation per station as of
  `t0`, with its age in minutes. It is causal and avoids needing to impute
  future station values.
- Initial pilot candidate: use observations released within the previous
  3 hours, preserving original hourly records; no interpolation or
  forward-fill beyond that age. Compare a 1-hour freshness window only as a
  coverage sensitivity, not a silent per-run change.
- Keep age as an explicit feature (e.g. `log1p(age_minutes)` normalized to a
  fixed scale) and provide a valid-observation mask. No future station values
  are supplied across the 8-hour forecast horizon.
- Optionally add a short causal history (latest four hourly observations per
  station) if data coverage supports it. This is a separate ablation from a
  single latest reading; missing timesteps need per-step masks and age.

## Candidate model representations to compare

Keep the shared feature builder and exact split constant; implement these
branches one at a time, beginning with cheap diagnostics. For all neural
variants, concatenate the final station embedding with the existing late
fusion modes before `output_network`.

### A. Nearest available station (simple baseline)

For each GSP and origin, choose the geographically nearest station with a
valid as-of reading under the frozen QC/age rule. Feed normalized GHI, age,
latitude/longitude offset from the GSP, and a valid mask through a small MLP.
If no station is available, feed a learned null embedding plus a zero mask.
Distance ranks stations but does not exclude them. This is easy to audit and
provides a useful lower-complexity reference.

### B. Fixed K nearest stations + masked set encoder (recommended first neural
model)

Select K nearest stations from the frozen station universe per GSP (K=8 is a
reasonable pilot setting; include all valid stations among those K). Each
station token contains normalized GHI, age, signed/local coordinate offsets,
distance, and validity/QC indicators. A shared small MLP encodes each token;
masked mean pooling (plus valid count/fraction) makes a fixed-size vector for
late fusion. Distances are features only; no radius cutoff. This handles
spatial heterogeneity while being smaller and easier to debug than attention.

### C. All-station distance-weighted pooling (non-neural comparator)

At each origin, calculate a masked inverse-distance weighted average of the
available station GHI values, accompanied by nearest distance, weighted mean
age, station count, and a missing mask. Feed these aggregate features through
a small MLP. Specify a stable weight such as `1 / (distance_km + d0)` and test
the selected `d0` on validation only. This provides a transparent spatial
interpolation baseline, although it may smooth away local variation.

For a 2–3 model initial comparison, use A, B, and C. Avoid adding graph neural
networks or attention over every station until these simpler representations
are working and their validation results justify the extra complexity.

## Data pipeline to build

1. **Metadata/QC audit (local, small):** from the cached 2020–2021 station
   files, export one row per station/record class with QC flag, `rec_st_ind`,
   `version_num`, `ob_hour_count`, missingness, value range, and sample rows.
   Check the CEDA guide and record the exact allowed QC codes and timestamp
   definitions. Confirm station coordinates and timestamp timezone/DST.
2. **As-of observation table (local):** write a deterministic script that
   produces a compact Parquet/CSV keyed by `(gsp_id, t0_utc, station_id)` for
   each selected origin and candidate station. Include value, interval start
   and end, release time, age at t0, QC fields, coordinates, distance, and
   `valid`. Audit random rows by hand and assert `release_time <= t0` for every
   valid feature. A compact table is copied/pulled with Git or staged to the
   data filesystem; do not commit raw station-year CSVs.
3. **Coverage report:** summarize valid station counts per GSP/split, age
   distributions, nearest valid station distance (descriptive), missing-set
   rate, QC mix, and how many baseline origins have zero valid stations.
   Compare candidate 1-hour and 3-hour age rules before finalizing the rule.
4. **Materialize ARC-friendly features:** either copy the small per-origin
   table to `$PVNET_DATA_ROOT` and load it through a custom Dataset, or create
   a compact per-origin tensor store with fixed K and masks. Keep the large
   satellite/UKV/PV_Live stores unchanged. Save a feature-generation manifest
   containing source checksums, code revision, QC rule, time rule, scaling,
   station metadata revision, and frozen origin/split manifest.
5. **Implement the dataset/model branch:** create a wrapper/extended exact
   origin dataset that attaches the MIDAS tensor for `(gsp_id, t0)` under a
   dedicated key, then add an optional station encoder to `LateFusionModel`
   with default disabled. Do not overload `generation` or the existing PV-site
   encoder. Add shape, all-missing, padding-mask, device, and finite-value
   checks.
6. **Run one-batch plumbing first:** on ARC, load one train and one validation
   batch, inspect shapes/masks, run forward and backward passes, and verify
   finite loss and gradients. Confirm baseline mode produces the same model
   path and checkpoint keys/behavior when the station branch is off.
7. **Paired training runs:** run baseline and each station representation
   with the same exact origin CSV and run settings. Select checkpoints only
   on July validation. Evaluate August test once after model selection. Save
   run manifests, validation curves, per-lead/per-GSP nMAE and quantile
   metrics, and p10/p50/p90 traces beside PV_Live.
8. **Analysis:** report paired differences on identical `(gsp_id, t0, lead)`
   rows, per-GSP and lead metrics, uncertainty intervals bootstrapped by day
   or origin blocks (not independent half-hours), and forecast trace examples
   stratified by station availability/age/distance. Treat this first
   three-month set as feasibility evidence, not a robust seasonal conclusion.

## Provisional recommendation

First settle QC/time semantics and generate the as-of feature table. Then
implement A (nearest station) as a plumbing baseline and B (K=8 masked set
encoder) as the primary learned modality. Add C as a transparent comparator
if it can reuse the feature table with little extra work. Keep the no-MIDAS
baseline as the paired control. Do not begin a longer 2020–2021 scale-up until
the three-month feature pipeline, checkpoint selection, test export, and paired
analysis all run end to end.

## Current evidence and unresolved checks

### First neural branch implementation

The first model path is implemented behind the optional `PVNET_MIDAS_FEATURES`
environment variable in `Luke-ARC/training/train_three_month_top10_pilot.py`.
Without that variable, the existing baseline config and dataset path are used.
With it, the runner attaches a fixed eight-row token array to each existing
sample and loads `late_fusion_8h_scaleup_midas.yaml`.

Each valid station token contains, in order:

1. hourly-mean GHI in W/m² divided by 1000;
2. eastward offset from the GSP reference point in km divided by 500;
3. northward offset in km divided by 500;
4. observation age in minutes divided by 180;
5. a validity mask (1 valid, 0 missing).

These are fixed physical scale factors, not statistics fitted on validation or
test data. Missing station rows are all zero, including the mask. A shared MLP
encodes the eight rows, masked mean pooling excludes missing rows, and the
valid fraction is included in the pooled representation. No station is
removed by a distance threshold; the existing nearest-eight reporting cohort
is used. Receipt time and QC code are not supplied to the model. Late receipts
remain a retrospective-study caveat, while QC codes remain unfiltered pending
the separate code-table review.

The new path is not ready for a full ARC job until a one-batch plumbing check
confirms the Parquet join, batch shape, forward/backward pass, and finite loss.
The baseline path remains the default and the MIDAS path uses the same frozen
origins, split, seed, optimizer, stopping rules, and test evaluation flow.

### Retrospective GHI inclusion decision (16 December 2026)

For the initial forecast-value experiment, include non-null MIDAS GHI selected
by observation end time even when `meto_stmp_time` is later than the
hypothetical forecast origin. Do not use receipt-time lateness as a hard
availability filter in this experiment. Retain both timestamps and a
`receipt_after_origin_minutes` feature/report so the late-record frequency and
distribution can be disclosed. This is a retrospective research choice to
test whether irradiance observations contain predictive information; it is
not a claim that every included record was operationally available at the
origin. The reason for the late archive timestamps is not established and
should be investigated before making claims about future operational
reliability.

For candidate selection, require at least 10% non-null hourly GHI coverage over
the pilot dates, then select the nearest K stations among those reporting
candidates. This prevents stations with no useful pilot-period GHI from
occupying nearest-station slots. Continue to report distance; do not apply a
distance cutoff. Keep a 3-hour observation-age limit for the initial feature
table and expose age as an input/diagnostic; compare alternative age windows
as a sensitivity rather than silently discarding older observations.

- The coverage audit in `Luke-ARC/validation/audit_midas_rss_gsp_overlap.py`
  currently defines availability as latest finite, version-1, one-hour GHI
  timestamp no more than 60 minutes before an origin. That is a temporal
  screening rule only; it does not check release time, QC flag interpretation,
  or spatial usefulness.
- The local cache contains 83 station files for each of 2020 and 2021 (about
  148 MB total). In a cached Lerwick 2020 file, sample `ob_end_time=00:00`
  rows have `meto_stmp_time` around 23:52 on the prior day. Most non-null GHI
  rows have `glbl_irad_amt_q=6` and `rec_st_ind=1011`; other rows include
  `glbl_irad_amt_q=6006` and `rec_st_ind=1022`. These are observations to
  investigate, not approved interpretations or final filters.
- The station data is not part of `ocf_data_sampler` or the current
  `LateFusionModel` sample contract. A custom small join/feature store and an
  optional PVNet encoder branch are needed.
- Do not alter the existing baseline run or historical output while developing
  this modality.

## Methods research: suitable station encoders

This section reviews methods for representing irregular station observations
and narrows the proposed pilot options. The papers below support architectural
properties; they do not establish that a specific encoder will improve PVNet.
The three-month experiment remains the empirical test.

### What the literature suggests

- **Treat stations as an unordered, variable-size set.** Deep Sets formalizes
  permutation-invariant processing using a shared per-item encoder and
  symmetric pooling. Set Transformer adds attention between set elements and
  attention pooling, while retaining permutation invariance. For our small
  station cohort, this supports a masked set encoder as a natural option; it
  does not require sorting stations into an arbitrary fixed order. See
  [Deep Sets (Zaheer et al., NeurIPS 2017)](https://arxiv.org/abs/1703.06114)
  and [Set Transformer (Lee et al., ICML 2019)](https://proceedings.mlr.press/v97/lee19d.html).
- **Encode relative geometry.** Recent sparse meteorological forecasting
  methods combine station observations and gridded forecast/reanalysis
  fields, often using graph or attention message passing. Their common useful
  idea is to make relationships between an observation location and the
  prediction location explicit. For this pilot, signed local east/north
  offsets and distance from station to GSP are simple, auditable features;
  absolute station IDs should not be the only spatial representation. See
  [Heterogeneous Spatiotemporal Graph Learning for Localized Sparse
  Meteorological Forecasting (ML4WX listing)](https://ml4wx.github.io/papers/doi-10.1109-tgrs.2025.3628905/)
  and [Mesh Interpolation Graph Network (NeurIPS 2025)](https://proceedings.nips.cc/paper_files/paper/2025/hash/23cf4f3fd33c2fb071fc40aee0ec2884-Abstract-Conference.html).
- **Use masking and age as first-class data.** Station inputs are asynchronous
  and intermittently missing. A missing token must be distinguished from a
  physical nighttime GHI of zero. Encode measurement age and a validity mask;
  aggregate only valid station tokens and pass valid count/fraction to fusion.
  This is a design implication of set processing and the archive, rather than
  a claim that any one cited network prescribes our exact fields.
- **Keep the first model small.** The pilot has only ten GSPs and three
  calendar months, so a high-capacity all-station graph transformer would be
  difficult to justify and could overfit. A nearest-station baseline and
  masked Deep Sets encoder give interpretable low-complexity comparisons.
  Attention is a follow-up if the simpler set encoder shows validation value
  and station interactions plausibly matter.

### Recommended experiment set

Keep the existing satellite + UKV + solar model as the control. On the exact
same rows and training recipe, compare these station branches:

1. **Nearest-valid station MLP (sanity baseline).** Select the closest
   station that passes the as-of/QC rule for each `(GSP, t0)`. Input GHI, age,
   local east/north offsets, distance, and a validity indicator. This answers
   whether the single most local observation provides a signal. Report how
   often there is no valid station; use a null embedding/mask rather than
   dropping those origins.
2. **Masked Deep Sets (recommended primary).** Build tokens for the K nearest
   stations in the frozen station universe (start with K=8, then optionally
   all stations as a sensitivity). Each token includes GHI, age, signed local
   offsets, distance, and agreed QC indicators. Apply a shared small MLP and
   masked mean pooling; concatenate valid count/fraction and a learned
   all-missing representation. This is permutation invariant, handles varying
   station availability, and directly matches the unordered observation-set
   structure.
3. **Distance-weighted aggregate (optional transparent comparator).** Compute
   an inverse-distance weighted GHI summary from all valid stations, with
   nearest distance, weighted age, count, and missing mask. Feed the summary
   through a small MLP. This is useful as a simple interpolation-like
   comparator, but does not learn complex station interactions. Fix the
   weighting formula before test evaluation; choose any tuning using July
   validation only.

Do not begin with Set Transformer/graph attention as one of the first three.
If the masked Deep Sets branch is useful, a small attention-pooling variant
can be a later, validation-selected ablation. Keep spatial offsets rather
than only absolute coordinates, and avoid a hard distance cutoff. A fixed K
selects the nearest candidate slots; all available stations inside those
slots remain eligible regardless of distance, and the distance distribution
must be reported.

### One important target-leakage distinction

MIDAS GHI is an input observation, while PV_Live is the forecast target. These
must remain separate in the data builder. At every origin, enforce the causal
availability condition using the verified release timestamp, not only the
nominal observation end time. Never interpolate using a later station record.
If the actual public release time cannot be established historically, report
the modality as retrospective/as-of-observation research rather than claiming
an operationally deployable feature; a conservative fixed latency sensitivity
can then quantify the effect.

### Implementation sequence based on this review

1. Consult the current CEDA catalogue/guide for `ob_end_time`,
   `meto_stmp_time`, timezone/DST convention, units, QC flag and `rec_st_ind`
   definitions. The cached examples alone do not settle their meanings.
2. Make the as-of join and export one auditable feature table. Verify every
   selected row satisfies the frozen release-time rule and inspect examples
   around night/day transitions, missing hours, duplicates, and DST changes.
3. Run a data-only report for station availability, observation age, distances
   (descriptive), QC classes, and all-missing GSP-origin pairs by split. Compare
   one-hour and three-hour freshness windows before locking the main policy.
4. Implement the nearest-station baseline and masked Deep Sets branch behind
   a new optional `midas` mode. Unit-check permutation invariance, masked
   padding invariance, all-missing behavior, finite outputs, and gradients.
5. Run a one-batch ARC smoke test, then paired baseline/nearest/Deep-Sets runs.
   Select checkpoints and any K/age sensitivity only on July validation; open
   August test results after the choices are frozen.
6. Add the distance-weighted aggregate only if the common feature builder
   makes it inexpensive. Do not multiply the number of train runs before the
   QC/time policy and paired evaluation are stable.

^ I think #1 was solved already

### Research references

- Zaheer et al., [Deep Sets](https://arxiv.org/abs/1703.06114), NeurIPS 2017.
- Lee et al., [Set Transformer: A Framework for Attention-based
  Permutation-Invariant Neural Networks](https://proceedings.mlr.press/v97/lee19d.html), ICML 2019.
- [Heterogeneous Spatiotemporal Graph Learning for Localized Sparse
  Meteorological Forecasting](https://ml4wx.github.io/papers/doi-10.1109-tgrs.2025.3628905/),
  ML4WX paper listing, 2025.
- [Mesh Interpolation Graph Network for Dynamic and Spatially Irregular
  Global Weather Forecasting](https://proceedings.nips.cc/paper_files/paper/2025/hash/23cf4f3fd33c2fb071fc40aee0ec2884-Abstract-Conference.html), NeurIPS 2025.
