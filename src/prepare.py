"""Acquire and align DOE Utah FORGE Pason records to published bit runs."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SOURCES = {
    "16A.csv": (1283, "16A(78)-32_time_data_10s_intervals.csv"),
    "56-pason.zip": (1295, "56-32_Pason_Archive.zip"),
    "78B.csv": (1330, "78B-32 10 sec data 27200701.csv"),
    "16B.zip": (1516, "16B_Pason.zip"),
}
SHARED = {
    "depth_ft": "Hole Depth (feet)", "bit_ft": "Bit Depth (feet)",
    "wob_klb": "Weight on Bit (klbs)", "rpm": "Rotary RPM (RPM)",
    "torque_kftlb": "Convertible Torque (kft_lb)",
    "spp_psi": "Standpipe Pressure (psi)", "flow_gpm": "Total Pump Output (gal_per_min)",
    "rop_fph": "On Bottom ROP (ft_per_hr)",
}
COLUMNS = {
    "16A": dict(depth_ft="Total Depth", wob_klb="Weight on Bit", rpm="Top Drive RPM",
                torque_ftlb="Top Drive Torque (ft-lbs)", spp_psi="Pump Pressure",
                flow_gpm="Flow In", rop_fph="ROP Depth/Hour", on_bottom="On Bottom"),
    "56": SHARED,
    "78B": SHARED,
    "16B": SHARED,
}


def read_well(well, setup):
    inverse = {source: dest for dest, source in setup.items()}
    if well == "56":
        frames = []
        seconds_column = "HH:MM:SS"
        with ZipFile(DATA / "56-pason.zip") as archive:
            for part in range(3, 7):
                with archive.open(f"27029986-{part}.csv") as stream:
                    chunks = pd.read_csv(stream, usecols=[*inverse, seconds_column],
                                         chunksize=100_000, low_memory=False)
                    for chunk in chunks:
                        seconds = pd.to_numeric(chunk[seconds_column].str[-2:], errors="coerce")
                        frames.append(chunk.loc[seconds.mod(10).eq(0), list(inverse)])
        frame = pd.concat(frames, ignore_index=True)
    elif well == "16B":
        with ZipFile(DATA / "16B.zip") as archive, archive.open("10 Second Data.csv") as stream:
            frame = pd.read_csv(stream, usecols=list(inverse), low_memory=False)
    else:
        frame = pd.read_csv(DATA / f"{well}.csv", usecols=list(inverse), low_memory=False)
    return frame.rename(columns=inverse).apply(pd.to_numeric, errors="coerce").replace(-999.25, np.nan)


def align(frame, runs):
    frame = frame.assign(
        bit_run_start_ft=np.nan, bit_diameter_m=np.nan, depth_bin=np.nan,
    )
    for run in runs.itertuples():
        mask = frame.depth_ft.between(run.start_ft, run.end_ft, inclusive="left")
        frame.loc[mask, "bit_run_start_ft"] = run.start_ft
        frame.loc[mask, "bit_diameter_m"] = run.diameter_in * 0.0254
        frame.loc[mask, "depth_bin"] = np.floor(
            (frame.loc[mask, "depth_ft"] - run.start_ft) * 0.3048 / 0.25
        )
    return frame


def clean(well, frame, runs):
    rows = len(frame)
    if "bit_ft" in frame:
        on_bottom = (frame.depth_ft - frame.bit_ft).abs() <= 1.0
    else:
        on_bottom = frame.on_bottom.eq(1)
    torque = frame.torque_ftlb if "torque_ftlb" in frame else frame.torque_kftlb * 1000
    frame = frame.assign(
        depth_m=frame.depth_ft * 0.3048,
        wob_kn=frame.wob_klb * 4.448221615,
        torque_knm=torque * 0.001355817948,
        flow_lpm=frame.flow_gpm * 3.785411784,
        rop_mph=frame.rop_fph * 0.3048,
    )
    if "spp_psi" in frame:
        frame["spp_mpa"] = frame.spp_psi * 0.006894757293
    else:
        frame["spp_mpa"] = np.nan
    frame.loc[frame.spp_mpa < 0, "spp_mpa"] = np.nan
    qualified = (on_bottom & frame.wob_kn.gt(0) & frame.rpm.gt(0)
                 & frame.rop_mph.gt(0) & frame.torque_knm.gt(0)
                 & frame.flow_lpm.gt(0))
    frame = align(frame.loc[qualified].copy(), runs).dropna(subset=["depth_bin"])
    frame["footage_m"] = (frame.depth_ft - frame.bit_run_start_ft) * 0.3048
    area_m2 = np.pi * frame.bit_diameter_m.pow(2) / 4
    frame["surface_bmse_mpa"] = (
        frame.wob_kn + 120 * np.pi * frame.rpm * frame.torque_knm / frame.rop_mph
    ) / (1000 * area_m2)
    columns = ["depth_m", "footage_m", "bit_diameter_m", "wob_kn", "rpm", "torque_knm",
               "flow_lpm", "spp_mpa", "rop_mph", "surface_bmse_mpa"]
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(
        subset=[column for column in columns if column != "spp_mpa"]
    )
    aligned = frame.groupby(["bit_run_start_ft", "depth_bin"], as_index=False)[columns].median()
    aligned.insert(0, "well", well)
    stats = {
        "raw_rows": rows, "on_bottom_positive_rows": int(qualified.sum()),
        "mapped_raw_rows": len(frame), "depth_bins": len(aligned),
        "summary": {col: {k: float(v) for k, v in aligned[col].dropna().quantile(
            [0, .05, .5, .95, 1]).items()} for col in columns if aligned[col].notna().any()},
    }
    return aligned, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    runs = pd.read_csv(DATA / "bit_runs.csv", dtype={"well": str})
    profile = {"bin_width_m": 0.25, "sources": {}, "wells": {}}
    for name, (submission, filename) in SOURCES.items():
        url = f"https://gdr.openei.org/files/{submission}/{quote(filename)}"
        path = DATA / name
        if args.download and not path.exists():
            temporary = path.with_suffix(".part")
            urlretrieve(url, temporary)
            temporary.replace(path)
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        profile["sources"][name] = {"url": url, "sha256": digest.hexdigest()}
    for well, setup in COLUMNS.items():
        aligned, stats = clean(well, read_well(well, setup), runs[runs.well.eq(well)])
        if aligned.empty:
            raise ValueError(f"No aligned data for {well}")
        aligned.to_parquet(DATA / f"{well}.parquet", index=False)
        profile["wells"][well] = stats
        print(well, stats["raw_rows"], stats["depth_bins"], flush=True)
    (ROOT / "results" / "dataset_profile.json").write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
