"""Rank current PV_Live GSP capacities and stage June 2020 targets for the top 10."""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import xarray as xr


API_ROOTS = ("https://api.pvlive.uk", "https://api.solar.sheffield.ac.uk")
RANKING_ENDPOINT = "/pvlive/api/v4/gsp_list"
GSP_ENDPOINT = "/pvlive/api/v4/gsp/{gsp_id}"
GSP_COUNT = 10
JUNE_START = pd.Timestamp("2020-06-01T00:00:00Z")
JUNE_END = pd.Timestamp("2020-07-01T00:00:00Z")
HISTORY_MINUTES = 120
FORECAST_MINUTES = 480
FREQUENCY = "30min"
REPO_ROOT = Path(__file__).resolve().parents[2]


class NoCapacityAvailableError(RuntimeError):
    """PV_Live responded successfully but exposed no positive capacity in range."""


def request_json(url: str, params: dict[str, str] | None = None) -> dict[str, Any]:
    """GET JSON with bounded retries and simple exponential backoff."""
    error: Exception | None = None
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, timeout=(20, 90))
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            error = exc
            if attempt < 3:
                delay = 2**attempt
                print(f"Request failed ({url}): {exc}; retrying in {delay}s", flush=True)
                time.sleep(delay)
    raise RuntimeError(f"Could not fetch {url}") from error


def parse_outturn(payload: dict[str, Any], source: str) -> pd.DataFrame:
    """Convert a PV_Live v4 response to a sorted, numeric frame."""
    frame = pd.DataFrame(payload.get("data", []), columns=payload.get("meta", []))
    required = {"datetime_gmt", "generation_mw", "capacity_mwp"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{source} response lacks columns {sorted(required - set(frame.columns))}")
    frame["datetime_gmt"] = pd.to_datetime(frame["datetime_gmt"], utc=True)
    for name in ("generation_mw", "capacity_mwp"):
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame.sort_values("datetime_gmt").drop_duplicates("datetime_gmt").reset_index(drop=True)


def write_json_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write the ranking state so an interrupted job can resume."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    temporary.replace(path)


def fetch_one_capacity(gsp_id: int, gsp_name: str, now: pd.Timestamp) -> dict[str, Any]:
    """Find the newest available finite effective capacity for one GSP."""
    # Allow for PV_Live publication latency, then walk backwards if that exact
    # half-hour has no row. The selected timestamp is recorded per GSP.
    first_snapshot = (now - pd.Timedelta(days=2)).floor("30min")
    last_error: str | None = None
    for day_back in range(15):
        snapshot = first_snapshot - pd.Timedelta(days=day_back)
        stamp = snapshot.strftime("%Y-%m-%dT%H:%M:%SZ")
        params = {"start": stamp, "end": stamp, "extra_fields": "capacity_mwp"}
        for root in API_ROOTS:
            try:
                payload = request_json(root + GSP_ENDPOINT.format(gsp_id=gsp_id), params)
                frame = parse_outturn(payload, root)
                if len(frame):
                    capacity = float(frame.iloc[0]["capacity_mwp"])
                    if np.isfinite(capacity) and capacity > 0:
                        return {
                            "gsp_id": gsp_id,
                            "gsp_name": gsp_name,
                            "capacity_mwp": capacity,
                            "capacity_time_utc": str(frame.iloc[0]["datetime_gmt"]),
                            "capacity_api": root,
                        }
            except (RuntimeError, ValueError, KeyError, IndexError) as exc:
                last_error = f"{root} {stamp}: {exc}"
        time.sleep(0.08)
    if last_error is None:
        raise NoCapacityAvailableError(
            f"PV_Live returned no positive capacity_mwp for GSP {gsp_id} ({gsp_name}) "
            f"at any queried snapshot from {first_snapshot:%Y-%m-%d} through "
            f"{(first_snapshot - pd.Timedelta(days=14)):%Y-%m-%d}."
        )
    raise RuntimeError(f"Could not retrieve finite capacity_mwp for GSP {gsp_id} ({gsp_name}): {last_error}")


def fetch_month(gsp_id: int, gsp_name: str, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, str]:
    """Fetch the month from primary then backup, requiring effective capacity."""
    params = {
        "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "extra_fields": "capacity_mwp",
    }
    errors = []
    for root in API_ROOTS:
        try:
            payload = request_json(root + GSP_ENDPOINT.format(gsp_id=gsp_id), params)
            frame = parse_outturn(payload, root)
            if not len(frame):
                raise ValueError("empty response")
            valid_generation = np.isfinite(frame["generation_mw"].to_numpy(float))
            capacities = frame["capacity_mwp"].to_numpy(float)
            if not np.isfinite(capacities[valid_generation]).all() or (capacities[valid_generation] <= 0).any():
                raise ValueError("capacity_mwp is missing or non-positive")
            return frame, root
        except (RuntimeError, ValueError, KeyError) as exc:
            errors.append(f"{root}: {exc}")
    raise RuntimeError(f"PV_Live failed for GSP {gsp_id} ({gsp_name}): " + " | ".join(errors))


def main() -> None:
    root_text = os.environ.get("PVNET_DATA_ROOT", "").strip()
    if not root_text:
        raise RuntimeError("Set PVNET_DATA_ROOT before running this script.")
    output_dir = Path(root_text).expanduser() / "scaleup_2020_june"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "top10_gsp_latest_capacity.json"
    ranking_path = output_dir / "gsp_capacity_ranking_latest.csv"
    ranking_state_path = output_dir / "gsp_capacity_ranking_progress.json"
    coverage_path = output_dir / "top10_pvlive_june_2020_coverage.csv"
    generation_store = output_dir / "pvlive_top10_june_2020_h120_f480.zarr"
    staging_store = output_dir / "pvlive_top10_june_2020_h120_f480.zarr.building"
    if generation_store.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing top-10 PV_Live generation store in "
            f"{output_dir}; inspect or move the existing files first."
        )
    primary = API_ROOTS[0]
    now = pd.Timestamp.now(tz="UTC")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        selected = pd.DataFrame(manifest["selected_gsps"])
        api_sources = dict(manifest.get("pvlive_api_sources", {}))
        ranking_run_time = manifest["ranking_run_time_utc"]
        ranking = pd.read_csv(ranking_path) if ranking_path.exists() else pd.DataFrame()
        if ranking_state_path.exists():
            ranking_state = json.loads(ranking_state_path.read_text())
            names = {int(row["gsp_id"]): str(row["gsp_name"]) for row in ranking_state["gsp_list"]}
            unavailable = dict(ranking_state.get("without_positive_capacity", {}))
        else:
            names = {int(row["gsp_id"]): str(row["gsp_name"]) for row in ranking.to_dict("records")}
            names.update({int(row["gsp_id"]): str(row["gsp_name"]) for row in manifest["selected_gsps"]})
            unavailable = {
                str(row["gsp_id"]): row.get("reason", "no positive capacity")
                for row in manifest.get("gsp_without_positive_capacity", [])
            }
            names.update({int(row["gsp_id"]): str(row["gsp_name"]) for row in manifest.get("gsp_without_positive_capacity", [])})
        print(f"Reusing frozen GSP selection from {manifest_path}", flush=True)
    else:
        if ranking_state_path.exists():
            ranking_state = json.loads(ranking_state_path.read_text())
            names = {int(row["gsp_id"]): str(row["gsp_name"]) for row in ranking_state["gsp_list"]}
            capacities = list(ranking_state.get("capacities", []))
            errors = dict(ranking_state.get("errors", {}))
            unavailable = dict(ranking_state.get("without_positive_capacity", {}))
            now = pd.Timestamp(ranking_state["ranking_run_time_utc"])
            print(
                f"Resuming capacity ranking: {len(capacities)}/{len(names)} GSPs saved; "
                f"ranking snapshot no later than {now - pd.Timedelta(days=2)} UTC",
                flush=True,
            )
        else:
            listing = request_json(primary + RANKING_ENDPOINT)
            rows = listing.get("data", [])
            names = {int(row[0]): str(row[1]) for row in rows if int(row[0]) != 0}
            if len(names) < GSP_COUNT:
                raise ValueError(f"PV_Live returned only {len(names)} non-national GSPs.")
            capacities = []
            errors = {}
            unavailable = {}
            ranking_state = {
                "ranking_run_time_utc": now.isoformat(),
                "gsp_list": [{"gsp_id": gid, "gsp_name": name} for gid, name in names.items()],
                "capacities": capacities,
                "errors": errors,
                "without_positive_capacity": unavailable,
            }
            write_json_checkpoint(ranking_state_path, ranking_state)

        completed_ids = {int(row["gsp_id"]) for row in capacities} | {int(gid) for gid in unavailable}
        pending_names = {gid: name for gid, name in names.items() if gid not in completed_ids}
        print(
            f"PV_Live capacity ranking: {len(names)} GSPs total; "
            f"{len(completed_ids)} already saved, {len(pending_names)} to retry/query",
            flush=True,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = {
                pool.submit(fetch_one_capacity, gsp_id, name, now): gsp_id
                for gsp_id, name in pending_names.items()
            }
            finished = 0
            for future in concurrent.futures.as_completed(futures):
                gsp_id = futures[future]
                finished += 1
                try:
                    row = future.result()
                    capacities.append(row)
                    errors.pop(str(gsp_id), None)
                    print(
                        f"Capacity saved: GSP {gsp_id} ({row['gsp_name']}) = "
                        f"{row['capacity_mwp']:.3f} MWp at {row['capacity_time_utc']}",
                        flush=True,
                    )
                except NoCapacityAvailableError as exc:
                    unavailable[str(gsp_id)] = f"{names[gsp_id]}: {exc}"
                    errors.pop(str(gsp_id), None)
                    print(f"No current positive capacity: GSP {gsp_id} ({names[gsp_id]}): {exc}", flush=True)
                except Exception as exc:
                    errors[str(gsp_id)] = f"{names[gsp_id]}: {exc}"
                    print(f"Capacity lookup unresolved for GSP {gsp_id} ({names[gsp_id]}): {exc}", flush=True)
                ranking_state["capacities"] = capacities
                ranking_state["errors"] = errors
                ranking_state["without_positive_capacity"] = unavailable
                write_json_checkpoint(ranking_state_path, ranking_state)
                if finished % 10 == 0 or finished == len(futures):
                    print(
                        f"Capacity ranking progress: {len(capacities)}/{len(names)} resolved; "
                        f"{len(unavailable)} without capacity; {len(errors)} unresolved; "
                        f"this attempt {finished}/{len(futures)}",
                        flush=True,
                    )
                if len(capacities):
                    progress_frame = pd.DataFrame(capacities).sort_values(
                        ["capacity_mwp", "gsp_id"], ascending=[False, True]
                    )
                    progress_frame.to_csv(ranking_path, index=False)
        if errors or len(capacities) + len(unavailable) != len(names):
            unresolved = [f"{gid} ({names[int(gid)]}): {error}" for gid, error in errors.items()]
            raise RuntimeError(
                f"Capacity ranking incomplete: {len(capacities)} ranked, {len(unavailable)} had no positive "
                f"capacity, {len(errors)} unresolved out of {len(names)} GSPs. "
                f"Progress is checkpointed in {ranking_state_path}; rerun this job to retry only unresolved GSPs. "
                + "; ".join(unresolved[:10])
            )
        ranking = pd.DataFrame(capacities).sort_values(
            ["capacity_mwp", "gsp_id"], ascending=[False, True]
        ).reset_index(drop=True)
        ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
        ranking.to_csv(ranking_path, index=False)
        ranking_state["capacities"] = ranking.to_dict("records")
        ranking_state["errors"] = {}
        ranking_state["without_positive_capacity"] = unavailable
        ranking_state["ranking_complete"] = True
        write_json_checkpoint(ranking_state_path, ranking_state)
        selected = ranking.head(GSP_COUNT).copy()
        import ocf_data_sampler
        from pyproj import Transformer

        location_file = (
            Path(ocf_data_sampler.__file__).parent
            / "gsp_location_data_legacy_format" / "uk_gsp_locations_20250109.csv"
        )
        locations = pd.read_csv(location_file)
        selected = selected.merge(
            locations[["gsp_id", "x_osgb", "y_osgb"]], on="gsp_id", how="left", validate="one_to_one"
        )
        if selected[["x_osgb", "y_osgb"]].isna().any().any():
            raise LookupError("One or more selected GSP IDs are missing from OCF's location table.")
        transformer = Transformer.from_crs(27700, 4326, always_xy=True)
        selected[["longitude", "latitude"]] = selected.apply(
            lambda row: pd.Series(transformer.transform(float(row.x_osgb), float(row.y_osgb))), axis=1
        )
        api_sources = {}
        ranking_run_time = now.isoformat()
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "ranking_api": primary + RANKING_ENDPOINT,
            "ranking_rule": "top 10 by latest finite positive capacity_mwp; queried no later than 48h before run with per-GSP fallback timestamps",
            "ranking_run_time_utc": ranking_run_time,
            "gsp_count_ranked": len(ranking),
            "gsp_count_without_positive_capacity": len(unavailable),
            "gsp_without_positive_capacity": [
                {"gsp_id": int(gid), "gsp_name": names[int(gid)], "reason": reason}
                for gid, reason in sorted(unavailable.items(), key=lambda item: int(item[0]))
            ],
            "full_ranking_csv": str(ranking_path),
            "selected_gsps": selected[["rank", "gsp_id", "gsp_name", "capacity_mwp", "capacity_time_utc", "capacity_api", "longitude", "latitude"]].to_dict("records"),
            "pvlive_api_sources": api_sources,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
        print("Selected latest-capacity top 10:", flush=True)
        print(selected[["rank", "gsp_id", "gsp_name", "capacity_mwp", "capacity_time_utc"]].to_string(index=False), flush=True)
        print(f"Frozen capacity manifest: {manifest_path}", flush=True)

    # Include the entire sampler context at both month boundaries. June t0s run
    # through June 30 23:30; targets continue eight hours beyond that.
    start = JUNE_START - pd.Timedelta(minutes=HISTORY_MINUTES)
    end = JUNE_END - pd.Timedelta(minutes=30) + pd.Timedelta(minutes=FORECAST_MINUTES)
    expected = pd.date_range(start, end, freq=FREQUENCY)
    generation = np.full((len(expected), GSP_COUNT), np.nan, dtype=np.float32)
    capacity = np.full_like(generation, np.nan)
    coverage_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futures = {
            pool.submit(fetch_month, int(row.gsp_id), str(row.gsp_name), start, end): col
            for col, row in enumerate(selected.itertuples(index=False))
        }
        for future in concurrent.futures.as_completed(futures):
            col = futures[future]
            gsp_row = selected.iloc[col]
            frame, api_root = future.result()
            api_sources[str(int(gsp_row.gsp_id))] = api_root
            actual = pd.DatetimeIndex(frame["datetime_gmt"])
            aligned = frame.set_index("datetime_gmt").reindex(expected)
            generation[:, col] = aligned["generation_mw"].to_numpy(np.float32)
            capacity[:, col] = aligned["capacity_mwp"].to_numpy(np.float32)
            missing = expected.difference(actual)
            invalid_generation = int((~np.isfinite(aligned["generation_mw"].to_numpy(float))).sum())
            coverage_rows.append({
                "rank": int(selected.iloc[col]["rank"]),
                "gsp_id": int(gsp_row.gsp_id),
                "gsp_name": str(gsp_row.gsp_name),
                "capacity_mwp_latest": float(gsp_row.capacity_mwp),
                "rows_returned": int(len(frame)),
                "rows_expected": int(len(expected)),
                "missing_timestamps": int(len(missing)),
                "missing_generation_values": invalid_generation,
                "missing_capacity_values": int((~np.isfinite(aligned["capacity_mwp"].to_numpy(float))).sum()),
                "api_source": api_root,
                "first_missing_utc": str(missing[0]) if len(missing) else "",
                "last_missing_utc": str(missing[-1]) if len(missing) else "",
            })
            print(
                f"PV_Live {len(coverage_rows)}/{GSP_COUNT}: GSP {int(gsp_row.gsp_id)} "
                f"({gsp_row.gsp_name}); rows={len(frame)}/{len(expected)}; missing={len(missing)}",
                flush=True,
            )

    coverage = pd.DataFrame(coverage_rows).sort_values("rank")
    coverage.to_csv(coverage_path, index=False)
    missing_capacity = np.isfinite(generation) & ~np.isfinite(capacity)
    if missing_capacity.any():
        raise ValueError(
            f"Historical capacity_mwp is missing in {int(missing_capacity.sum())} aligned cells. "
            f"Coverage report saved to {coverage_path}; no generation store was written."
        )

    ds = xr.Dataset(
        {
            "generation_mw": (("time_utc", "location_id"), generation),
            "capacity_mwp": (("time_utc", "location_id"), capacity),
        },
        coords={
            "time_utc": ("time_utc", expected.tz_localize(None).to_numpy()),
            "location_id": ("location_id", selected["gsp_id"].to_numpy(np.int32)),
            "longitude": ("location_id", selected["longitude"].to_numpy(np.float64)),
            "latitude": ("location_id", selected["latitude"].to_numpy(np.float64)),
        },
        attrs={
            "generation_source": "PV_Live v4 GSP outturn API",
            "ranking_rule": "top 10 by latest available effective capacity_mwp",
            "ranking_query_utc": now.isoformat(),
            "ranking_capacity_sources": json.dumps(api_sources, sort_keys=True),
        },
    )
    ds["capacity_mwp"].attrs["note"] = "Historical PV_Live effective capacity_mwp; not installed-capacity proxy."
    if staging_store.exists():
        shutil.rmtree(staging_store)
    try:
        ds.to_zarr(staging_store, mode="w", consolidated=True, zarr_format=2)
        staging_store.rename(generation_store)
    except Exception:
        if staging_store.exists():
            shutil.rmtree(staging_store)
        raise

    manifest.update({
        "month_start_utc": str(JUNE_START),
        "month_end_exclusive_utc": str(JUNE_END),
        "target_context_start_utc": str(start),
        "target_context_end_utc": str(end),
        "pvlive_api_sources": api_sources,
        "selected_gsps": selected[["rank", "gsp_id", "gsp_name", "capacity_mwp", "capacity_time_utc", "capacity_api", "longitude", "latitude"]].to_dict("records"),
        "gsp_count_ranked": len(ranking),
        "gsp_count_without_positive_capacity": len(unavailable),
        "gsp_without_positive_capacity": [
            {"gsp_id": int(gid), "gsp_name": names[int(gid)], "reason": reason}
            for gid, reason in sorted(unavailable.items(), key=lambda item: int(item[0]))
        ],
        "coverage_csv": str(coverage_path),
        "full_ranking_csv": str(ranking_path),
        "generation_store": str(generation_store),
    })
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    print(f"Coverage report: {coverage_path}", flush=True)
    print(f"Generation/target store: {generation_store}", flush=True)
    print(f"Frozen top-10 manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
