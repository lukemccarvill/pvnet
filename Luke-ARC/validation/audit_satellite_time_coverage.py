"""Audit 5-minute scan coverage in OCF's public SEVIRI archive.

Run on ARC with the PVNet environment. This reads only Zarr coordinates and
writes compact CSV/JSON reports under ``$PVNET_DATA_ROOT/satellite_audit``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import ocf_blosc2  # noqa: F401; registers the archive codec
import pandas as pd
import xarray as xr


ARCHIVES = {
    2020: "gs://public-datasets-eumetsat-solar-forecasting/satellite/EUMETSAT/SEVIRI_RSS/v4/2020_nonhrv.zarr",
    2021: "gs://public-datasets-eumetsat-solar-forecasting/satellite/EUMETSAT/SEVIRI_RSS/v4/2021_nonhrv.zarr",
}
SCAN = pd.Timedelta(minutes=5)
SAMPLE = pd.Timedelta(minutes=30)
SAT_CONTEXT = pd.Timedelta(minutes=30)  # sampler requests t0-30, t0-25, ..., t0


def longest_missing_run(missing: pd.DatetimeIndex) -> dict[str, object] | None:
    """Return the longest consecutive run of absent scan timestamps."""
    if len(missing) == 0:
        return None
    missing = missing.sort_values()
    run_breaks = np.flatnonzero(np.diff(missing.as_unit("ns").asi8) != SCAN.value) + 1
    runs = np.split(missing, run_breaks)
    run = max(runs, key=len)
    return {
        "first_missing_scan": str(run[0]),
        "last_missing_scan": str(run[-1]),
        "missing_scans": len(run),
        "minutes": len(run) * SCAN.total_seconds() / 60,
    }


def main() -> None:
    root = os.environ.get("PVNET_DATA_ROOT")
    if not root:
        raise RuntimeError("Set PVNET_DATA_ROOT to a persistent output directory")
    out = Path(root) / "satellite_audit"
    out.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for year, url in ARCHIVES.items():
        print(f"Opening coordinate metadata for {year}: {url}", flush=True)
        ds = xr.open_zarr(url, consolidated=False, chunks=None, storage_options={"token": "anon"})
        try:
            var = ds[next(iter(ds.data_vars))]
            tdim = "time" if "time" in var.dims else "time_utc"
            observed = pd.DatetimeIndex(pd.to_datetime(var[tdim].values)).sort_values().unique()
        finally:
            ds.close()

        # Report the archive span plus each full calendar month. Preserve the
        # 5-minute source index; usable t0s require all seven context scans.
        periods = [(f"{year}-full", pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year+1}-01-01"))]
        periods += [(f"{year}-{m:02d}", pd.Timestamp(year, m, 1), pd.Timestamp(year + (m == 12), 1 if m == 12 else m + 1, 1)) for m in range(1, 13)]
        rows = []
        for label, start, end in periods:
            expected = pd.date_range(start, end - SCAN, freq=SCAN)
            got = expected.intersection(observed)
            missing = expected.difference(observed)
            origins = pd.date_range(start, end - SAMPLE, freq=SAMPLE)
            usable = 0
            missing_context = 0
            # Pandas may retain microsecond-resolution source coordinates;
            # normalize all integer timestamps to ns before arithmetic.
            observed_ns = observed.as_unit("ns").asi8
            for t0 in origins.as_unit("ns").asi8:
                required = t0 + np.arange(-6, 1, dtype=np.int64) * SCAN.value
                # Direct membership avoids boundary/indexing mistakes around
                # searchsorted and counts only the seven exact scan times.
                if np.isin(required, observed_ns, assume_unique=True).all():
                    usable += 1
                else:
                    missing_context += 1
            rows.append({
                "period": label, "expected_scans": len(expected), "available_scans": len(got),
                "missing_scans": len(missing), "scan_coverage": len(got) / len(expected),
                "longest_missing_run": longest_missing_run(missing), "candidate_30min_origins": len(origins),
                "origins_with_all_7_satellite_frames": usable,
                "origins_dropped_for_satellite_context": missing_context,
                "missing_timestamps": [str(x) for x in missing],
            })
            print(f"{label}: {len(got)}/{len(expected)} scans; {usable}/{len(origins)} origins retain full satellite context", flush=True)

        summaries[str(year)] = rows
        pd.DataFrame([{**r, "longest_missing_run": json.dumps(r["longest_missing_run"]), "missing_timestamps": ""} for r in rows]).drop(columns="missing_timestamps").to_csv(out / f"satellite_coverage_{year}.csv", index=False)
        (out / f"satellite_missing_scans_{year}.json").write_text(json.dumps({r["period"]: r["missing_timestamps"] for r in rows}, indent=2) + "\n")
    (out / "satellite_coverage_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(f"Reports written to {out}", flush=True)


if __name__ == "__main__":
    main()
