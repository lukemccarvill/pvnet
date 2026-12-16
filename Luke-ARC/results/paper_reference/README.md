# Published nMAE reference

`paper_figure1_validation_gsp_nmae.png` is a crop of Figure 1 on page 4 of:

> D. James Fulton, Jacob Bieker, Peter Dudfield, Solomon Cotton, Zakari Watts,
> and Jack Kelly, “Forecasting Regional PV Power in Great Britain with a
> Multi-Modal Late Fusion Network,” Tackling Climate Change with Machine
> Learning workshop at ICLR 2024.

Paper PDF: <https://s3.us-east-1.amazonaws.com/climate-change-ai/papers/iclr2024/46/paper.pdf>

The paper says Figure 1 reports validation nMAE for the 50th percentile. It
defines nMAE as MAE after normalizing GSP outturn by effective capacity. The
paper describes training on 1.6 million samples from 2020-01-01 through
2022-05-07 and validation on 32,000 randomly selected samples from
2022-05-08 through 2023-05-07, across 317 GSPs. It reports validation curves;
the paper does not describe a separate held-out test curve.

`paper_validation_gsp_nmae_digitized.csv` contains approximate pixel
digitizations of all seven plotted curves at 30-minute horizons. The values
are fractions (for example, 0.03 is 3% nMAE). The plotting image has finite
resolution, so these are reference estimates, not the authors' original
metrics. Where same-color curves could not be separated, the CSV records a
shared pixel estimate. The satellite-only curve leaves the plotted y-range
after 1.5 hours, so later values are blank.

Regenerate the CSV with:

```bash
.venv/bin/python Luke-ARC/analysis/digitize_paper_validation_nmae.py
```

The closest input comparison for this project is the paper's UKV + EUMETSAT
curve. The paper's UKV + IFS + EUMETSAT curve is also shown as its full-input
reference. Treat both as context rather than a controlled benchmark: the
paper covers 317 GSPs and its training date range includes our June and August
2020 test months, while this pilot trains only on June 2020 and evaluates a
frozen top-10 cohort.
