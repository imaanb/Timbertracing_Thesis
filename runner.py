"""
runner.py
---------
Batch-run ProvenanceRunner experiments defined in a CSV file.

Usage:
    python runner.py                          # uses experiments.csv by default
    python runner.py --csv my_experiments.csv
    python runner.py --csv my_experiments.csv --exp exp_1 exp_3   # run specific rows

CSV columns (data/experiments.csv):
    run_id                 Unique experiment identifier. Used as run_name.
    method                 str  – "GPR" | "RF_GPR" | "random"
    feature_types          str  – Python-list literal, e.g. "['isotope']" or "['isotope', 'genetic']"
    use_env_var            bool – whether to use environmental covariates (True/False)
    test_method            str  – "KF_RND" | "KF_GRD" | "KF_GCN" | "KF_GCE" | "KF_GCS" | "KF_GCW"

All other settings (n_iters, lr, noise_init, prior_type, etc.) are taken from config.py.
"""

import argparse
import ast
import gc
import json
import logging
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd


starting_experiment = 1
# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("runner")


# ---------------------------------------------------------------------------
# Type-casting helpers
# ---------------------------------------------------------------------------

def _to_bool(val) -> bool:
    """Accept True/False/1/0/'true'/'false'/'yes'/'no'."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    return str(val).strip().lower() in ("true", "1", "yes")


def _to_list(val, dtype=str):
    """Split a comma-separated string into a typed list. Already-list values pass through."""
    if isinstance(val, list):
        return [dtype(v) for v in val]
    if pd.isna(val) or str(val).strip() == "":
        return None
    return [dtype(v.strip()) for v in str(val).split(",") if v.strip()]


def _to_optional(val, dtype):
    """Return None if blank/NaN, else cast to dtype."""
    if pd.isna(val) or str(val).strip() == "":
        return None
    return dtype(val)


def _to_dict(val):
    """Parse a JSON / Python-literal dict string, or return None."""
    if pd.isna(val) or str(val).strip() == "":
        return None
    try:
        return json.loads(str(val))
    except json.JSONDecodeError:
        return ast.literal_eval(str(val))


# ---------------------------------------------------------------------------
# CSV row → ProvenanceRunner kwargs
# ---------------------------------------------------------------------------
# Only the five columns present in data/experiments.csv are mapped.
# All other config values come from config.py defaults.
def _parse_feature_types(val):
    """Parse feature_types from CSV: handles '["isotope"]', "['isotope', 'genetic']", etc."""
    if pd.isna(val) or str(val).strip() == "":
        return None
    s = str(val).strip()
    try:
        result = ast.literal_eval(s)
        if isinstance(result, list):
            return [str(x) for x in result]
    except (ValueError, SyntaxError):
        pass
    return _to_list(val, str)


_COLUMN_MAP = {
    # csv_column  →  (constructor_kwarg, cast_function)
    "run_id":       ("run_name",              lambda v: _to_optional(v, str)),
    "method":       ("main_method_override",  lambda v: _to_optional(v, str)),
    "feature_types":("feature_types_override",_parse_feature_types),
    "use_env_var":  ("use_env_var_override",  lambda v: None if pd.isna(v) or str(v).strip() == "" else _to_bool(v)),
    "test_method":  ("test_method_override",  lambda v: _to_optional(v, str)),
}


def _flatten_result(result) -> pd.DataFrame:
    """
    Convert the return value of ProvenanceRunner.run() to a flat DataFrame.

    Handles both return shapes:
      - dict  {sample_id: {sample_name, real_lat, ...}}  (run_random_test)
      - list  [{fold_num: fold_results_dict}, ...]        (fold-based methods)
    """
    rows = []

    if isinstance(result, dict):
        # run_random_test style
        for sample_id, data in result.items():
            if not isinstance(data, dict):
                continue
            rows.append({
                "fold": None,
                "sample_id": sample_id,
                "sample_name": data.get("sample_name", ""),
                "real_lat":    data.get("real_lat", ""),
                "real_lon":    data.get("real_lon", ""),
                "pred_lat":    data.get("pred_lat", ""),
                "pred_lon":    data.get("pred_lon", ""),
                "distance_km": data.get("distance_km", ""),
            })

    elif isinstance(result, list):
        # fold-based style: [{fold_num: fold_results_dict}, ...]
        for fold_dict in result:
            if not isinstance(fold_dict, dict):
                continue
            for fold_num, fold_results in fold_dict.items():
                if fold_results is None:
                    continue
                for sample_id, data in fold_results.items():
                    if not isinstance(data, dict):
                        continue
                    rows.append({
                        "fold":        fold_num,
                        "sample_id":   sample_id,
                        "sample_name": data.get("sample_name", ""),
                        "real_lat":    data.get("real_lat", ""),
                        "real_lon":    data.get("real_lon", ""),
                        "pred_lat":    data.get("pred_lat", ""),
                        "pred_lon":    data.get("pred_lon", ""),
                        "distance_km": data.get("distance_km", ""),
                    })

    return pd.DataFrame(rows)


def row_to_kwargs(row: pd.Series) -> dict:
    """Convert one CSV row to a dict of ProvenanceRunner keyword arguments."""
    kwargs = {}
    for csv_col, (kwarg_name, cast_fn) in _COLUMN_MAP.items():
        if csv_col in row.index:
            try:
                cast_val = cast_fn(row[csv_col])
            except Exception as exc:
                log.warning("  Column '%s' cast failed (%s) — using None", csv_col, exc)
                cast_val = None
            if cast_val is not None:   # only pass non-None to let class defaults win
                kwargs[kwarg_name] = cast_val
    return kwargs


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiments(csv_path: str, exp_filter: list[str] | None = None) -> pd.DataFrame:
    """
    Read experiments from *csv_path* and run each one.

    Parameters
    ----------
    csv_path    : path to the experiments CSV
    exp_filter  : optional list of exp_name values to run (runs all if None)

    Returns
    -------
    summary DataFrame with exp_name, status, elapsed_s, and error columns.
    """
    from Timbertracing_Thesis.PIPELINE_SPEARMAN import ProvenanceRunner  # noqa: PLC0415

    out_dir = Path("out1")
    out_dir.mkdir(exist_ok=True)

    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = df.columns.str.strip()

    if "run_id" not in df.columns:
        raise ValueError("CSV must contain a 'run_id' column.")

    # Ensure run_id is a string for consistent filtering
    df["run_id"] = df["run_id"].astype(str).str.strip()

    if exp_filter:
        df = df[df["run_id"].isin([str(e) for e in exp_filter])].reset_index(drop=True)
        if df.empty:
            log.warning("No experiments matched the filter: %s", exp_filter)
            return pd.DataFrame()

    log.info("Found %d experiment(s) to run.", len(df))

    summary_rows = []
    all_results = {}  # Store results by exp_name for statistics

    for _, row in df[starting_experiment:].iterrows():
        exp_name = str(row["run_id"])
        log.info("=" * 60)
        log.info("Starting experiment: %s", exp_name)
        log.info("=" * 60)

        kwargs = row_to_kwargs(row)
        log.info("  Parameters:")
        for k, v in kwargs.items():
            log.info("    %-35s = %s", k, v)

        t0 = time.perf_counter()
        status = "OK"
        error_msg = ""

        try:
            runner = ProvenanceRunner(**kwargs)
            result = runner.run()

            # Save per-experiment results immediately, then free memory
            result_df = _flatten_result(result)
            settings_str = json.dumps(kwargs, indent=2, default=str)
            log.info("  Settings:\n%s", settings_str)
            result_path = out_dir / f"results_{exp_name}.csv"
            result_df.to_csv(result_path, index=False)
            log.info("  Saved %d rows to %s", len(result_df), result_path)
            
            # Store results for statistics
            all_results[exp_name] = result_df
             # Calculate and log statistics
            if "distance_km" in result_df.columns:
                dist_km = pd.to_numeric(result_df["distance_km"], errors="coerce")
                mean_dist = dist_km.mean()
                median_dist = dist_km.median()
                log.info("  Distance statistics: mean=%.2f km, median=%.2f km", mean_dist, median_dist)

        except Exception:
            status = "FAILED"
            error_msg = traceback.format_exc()
            log.error("Experiment '%s' FAILED:\n%s", exp_name, error_msg)
        finally:
            # Free the runner and any large objects it holds
            try:
                del runner, result, result_df
            except NameError:
                pass
            gc.collect()
            elapsed = time.perf_counter() - t0

        summary_rows.append({
            "run_id":    exp_name,
            "status":    status,
            "elapsed_s": round(elapsed, 1),
            "error":     error_msg,
        })

    summary = pd.DataFrame(summary_rows)

    # Print a compact summary table
    log.info("\n%s", "=" * 60)
    log.info("EXPERIMENT SUMMARY")
    log.info("%s", "=" * 60)
    for _, r in summary.iterrows():
        log.info("  %-20s  %-8s  %8.1fs", r["run_id"], r["status"], r["elapsed_s"])

    # Save summary next to the CSV
    out_path = Path(csv_path).with_name("results_summary.csv")
    summary.to_csv(out_path, index=False)
    log.info("Summary saved to %s", out_path)

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(
        description="Run provenance experiments defined in a CSV file."
    )
    p.add_argument(
        "--csv",
        default="data/experiments.csv",
        help="Path to the experiments CSV (default: data/experiments.csv)",
    )
    p.add_argument(
        "--exp",
        nargs="+",
        default=None,
        metavar="RUN_ID",
        help="Run only these run_id values (e.g. --exp 1 3). "
             "Runs all by default.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_experiments(csv_path=args.csv, exp_filter=args.exp)


