#!/usr/bin/env python
# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Describe R-hat exceedances against parameter count and effective sample size.

Read stored draws and summarise R-hat for an approximation to the gate's sampled
parameter set and for stored reporting grids. Group exceedances by ESS and model.
This is a descriptive audit of the recorded fits, not a simulation calibrated
under known convergence. Parameter dependence affects maxima; the tables do not
show that failures arise solely from multiplicity or set an implied minimum ESS.

A centred or non-centred representation can have different sampling behaviour.
Stored reporting grids provide another set of diagnostics but cannot certify
unscreened quantities. Compact traces can also change which variables are present.

Usage::

    python scripts/experiments/rhat_gate_calibration.py
    python scripts/experiments/rhat_gate_calibration.py --models vg11 vg12

Write per-model and pooled tables under
``<output-root>/comparisons/rhat_calibration/``.
"""

from __future__ import annotations

import argparse
import os

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr

from vocab_growth import environment as env

#: Dimensions that mark a variable as a function of a *grid* rather than a
#: parameter: observations, the concatenated predictor grid, and the plot/query
#: grids the report reads.
GRID_DIMS = ("obs_id", "all_id", "plot_id", "query_id")
REPORTED_SUFFIXES = ("_plot", "_query")

#: ESS bins for the exceedance-rate table. The project's explicit floor is 400.
ESS_BINS = [0, 400, 800, 1600, 3200, 6400, 12800, np.inf]


def _is_grid(dims: tuple[str, ...]) -> bool:
    return any(d in GRID_DIMS or d.startswith("obs_") for d in dims)


def _screened_variables(post: xr.Dataset) -> list[str]:
    """Variables standing in for the gate's screened set.

    Non-grid variables, minus any scaled random effect whose ``_raw`` counterpart
    is also stored — the sampled half is the ``_raw`` one, and counting both
    would double-count a single degree of freedom. (Compacted traces have
    already dropped the scaled copies, so this only bites on ``full`` traces.)
    """
    names = []
    for name, var in post.data_vars.items():
        dims = tuple(d for d in var.dims if d not in ("chain", "draw"))
        if _is_grid(dims):
            continue
        if f"{name}_raw" in post.data_vars:
            continue
        names.append(name)
    return sorted(names)


def _reported_variables(post: xr.Dataset) -> list[str]:
    return sorted(n for n in post.data_vars if n.endswith(REPORTED_SUFFIXES))


def _rhat_ess(post: xr.Dataset, name: str) -> tuple[np.ndarray, np.ndarray]:
    d = post[name].load()
    ds = d.to_dataset(name="x")
    r = np.atleast_1d(np.asarray(az.rhat(ds)["x"].values)).ravel()
    e = np.atleast_1d(np.asarray(az.ess(ds)["x"].values)).ravel()
    del d, ds
    return r, e


def scan_model(label: str, trace_path: str) -> tuple[dict, pd.DataFrame]:
    """Return the per-model row and the per-parameter (r_hat, ess) frame."""
    t = xr.open_datatree(trace_path)
    post = t["posterior"].to_dataset()
    rows = []
    for name in _screened_variables(post):
        r, e = _rhat_ess(post, name)
        rows.append(pd.DataFrame({"model": label, "variable": name, "r_hat": r, "ess": e}))
    params = (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["model", "variable", "r_hat", "ess"])
    )

    rep_r, rep_e = [], []
    for name in _reported_variables(post):
        r, e = _rhat_ess(post, name)
        rep_r.append(r)
        rep_e.append(e)
    rep_r = np.concatenate(rep_r) if rep_r else np.array([np.nan])
    rep_e = np.concatenate(rep_e) if rep_e else np.array([np.nan])
    t.close()

    pr = params["r_hat"].to_numpy()
    pr = pr[~np.isnan(pr)]
    summary = {
        "model": label,
        "n_parameters": int(pr.size),
        "max_rhat_parameters": float(np.nanmax(pr)) if pr.size else np.nan,
        "n_over_1.01_parameters": int((pr > 1.01).sum()),
        "median_rhat_parameters": float(np.nanmedian(pr)) if pr.size else np.nan,
        "min_ess_parameters": float(np.nanmin(params["ess"])) if pr.size else np.nan,
        "n_reported_points": int(rep_r[~np.isnan(rep_r)].size),
        "max_rhat_reported": float(np.nanmax(rep_r)),
        "n_over_1.01_reported": int((rep_r > 1.01).sum()),
        "min_ess_reported": float(np.nanmin(rep_e)),
    }
    return summary, params


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="*", default=None, help="Output dir names or keys.")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()
    env.set_output_root(args.output_dir)
    root = env.output_root()

    candidates: list[tuple[str, str]] = []
    models_dir = os.path.join(root, "models")
    for name in sorted(os.listdir(models_dir)):
        path = os.path.join(models_dir, name, "trace.nc")
        if os.path.isfile(path):
            candidates.append((name, path))
    # The retained VG11 fit is the case that prompted this; include it explicitly.
    failed_dir = os.path.join(root, "failed")
    if os.path.isdir(failed_dir):
        for name in sorted(os.listdir(failed_dir)):
            path = os.path.join(failed_dir, name, "trace.nc")
            if os.path.isfile(path):
                candidates.append((f"{name} [failed]", path))
    if args.models:
        wanted = [m.lower() for m in args.models]
        candidates = [c for c in candidates if any(w in c[0].lower() for w in wanted)]

    out_dir = os.path.join(root, "comparisons", "rhat_calibration")
    os.makedirs(out_dir, exist_ok=True)

    # Write per-model rows as they are produced, and skip any already present:
    # a scan of the whole family takes tens of minutes across multi-gigabyte
    # traces. A complete scan removes the partial file, so the next one reads
    # every trace again rather than reporting fits that have been replaced.
    partial_path = os.path.join(out_dir, "rhat_by_model_partial.csv")
    params_path = os.path.join(out_dir, "rhat_by_parameter.csv")
    done: set[str] = set()
    if os.path.isfile(partial_path):
        done = set(pd.read_csv(partial_path)["model"])
        print(f"[resume] {len(done)} model(s) already scanned; skipping them")
    elif os.path.isfile(params_path):
        os.remove(params_path)

    summaries, failures = [], 0
    for label, path in candidates:
        if label in done:
            continue
        size = os.path.getsize(path) / 1024**3
        print(f"[scan] {label}  ({size:.1f} GiB)", flush=True)
        try:
            summary, params = scan_model(label, path)
        except Exception as exc:  # noqa: BLE001 - one bad trace must not sink the scan
            print(f"       failed: {type(exc).__name__}: {exc}", flush=True)
            failures += 1
            continue
        summaries.append(summary)
        pd.DataFrame([summary]).to_csv(
            partial_path, mode="a", header=not os.path.isfile(partial_path), index=False
        )
        params.to_csv(
            params_path, mode="a", header=not os.path.isfile(params_path), index=False
        )
        print(
            f"       {summary['n_parameters']:6d} params  max r_hat "
            f"{summary['max_rhat_parameters']:.4f}  "
            f"#>1.01 {summary['n_over_1.01_parameters']}   |   reported: max "
            f"{summary['max_rhat_reported']:.4f}  "
            f"#>1.01 {summary['n_over_1.01_reported']}",
            flush=True,
        )

    if not (summaries or done):
        print("nothing scanned")
        return 1

    # Aggregate from the durable per-model file so a resumed scan sees every row.
    by_model = pd.read_csv(partial_path)
    allp_src = pd.read_csv(params_path)
    by_model.to_csv(os.path.join(out_dir, "rhat_by_model.csv"), index=False)

    allp = allp_src.dropna(subset=["r_hat", "ess"])
    allp["ess_bin"] = pd.cut(allp["ess"], ESS_BINS)
    by_ess = (
        allp.groupby("ess_bin", observed=True)
        .agg(
            n=("r_hat", "size"),
            median_rhat=("r_hat", "median"),
            p99_rhat=("r_hat", lambda s: float(np.percentile(s, 99))),
            max_rhat=("r_hat", "max"),
            frac_over_1_01=("r_hat", lambda s: float((s > 1.01).mean())),
        )
        .reset_index()
    )
    by_ess.to_csv(os.path.join(out_dir, "rhat_by_ess.csv"), index=False)
    if not failures:
        os.remove(partial_path)

    print("\n=== per model ===")
    print(by_model.to_string(index=False))
    print("\n=== exceedance by ESS (pooled over models) ===")
    print(by_ess.to_string(index=False))
    print(f"\nwritten to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
