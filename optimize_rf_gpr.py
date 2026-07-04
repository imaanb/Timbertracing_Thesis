"""
optimize_rf_gpr_hyperparams.py
================================
Optuna-based hyperparameter optimization for the RF + GPR Student-t provenance model.

Search space
────────────
GP
    lr               float [1e-4, 0.5]     log-uniform
    n_iters          int   [10,  150]       step=10
    noise_init       float [1e-4, 1.0]     log-uniform
    matern_nu        cat   {0.5, 1.5, 2.5}

RF (Random Forest mean function)
    rf_n_estimators  int   [50,  600]       step=50
    rf_min_samples   int   [1,   20]
    rf_max_features  cat   {'sqrt', 'log2', 0.5, 0.8}

Pipeline
    spearman_threshold    float [0.0, 0.5]  step=0.05
    correlation_threshold float [0.0, 0.9]  step=0.1

Objective: minimise mean MAP Haversine distance (km) over K-fold CV.

Usage
-----
    python optimize_rf_gpr_hyperparams.py
    python optimize_rf_gpr_hyperparams.py --n-trials 100 --n-jobs 2
"""

import os
import gc
import json
import argparse
import warnings
import numpy as np
import pandas as pd
import torch
import gpytorch
import optuna
from optuna.samplers import TPESampler
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
import sys

warnings.filterwarnings("ignore")

sys.path.append('..')
from Timbertracing_Thesis.config import (
    LAT_MAX, LAT_MIN, LON_MAX, LON_MIN,
    GRID_RESOLUTION, DATA_PATH,
    FEATURE_TYPES, FEATURES_DICT,
    USE_ENV_VAR, ENV_VARS,
    GPR_N_ITERS as DEFAULT_N_ITERS,
    GPR_LR as DEFAULT_LR,
    PLOT_HPD, VERBOSE, GPR_MEAN,
    DROP_CORRELATION, CORRELATION_THRESHOLD,
)
GRID_PATH = "data/congo_basin_grid_parallel_soil.csv"
GRID_RESOLUTION = 100
# Import the RF-GPR pipeline and feature extractor
import Timbertracing_Thesis.rf_studentt as _rf_mod
from Timbertracing_Thesis.rf_studentt import run_RF_gpr_pipeline, _extract_features

BBOX   = (LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Coarse grid during search; full resolution only at final inference
HPO_GRID_RESOLUTION = 75


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Module-level nu patch  (no __init__ monkey-patching — avoids closure bugs)
# ─────────────────────────────────────────────────────────────────────────────

# Add the variable to the RF-GPR module so SingleIsoGPModel can read it
if not hasattr(_rf_mod, '_MATERN_NU'):
    _rf_mod._MATERN_NU = 2.5


def _patch_matern_nu(nu: float):
    """Write nu into the module-level variable that SingleIsoGPModel reads."""
    if getattr(_rf_mod, '_MATERN_NU', None) == nu:
        return
    _rf_mod._MATERN_NU = nu
    print(f"  [HPO] RF-GPR Matern nu → {nu}")


# ─────────────────────────────────────────────────────────────────────────────
# NOTE: also edit SingleIsoGPModel in provenance_gptorch_RF_GPR.py to read nu
# from the module variable instead of hard-coding 2.5:
#
#   import sys as _sys
#   _nu = getattr(_sys.modules[__name__], '_MATERN_NU', 2.5)
#   matern = gpytorch.kernels.MaternKernel(nu=_nu, ard_num_dims=2)
#
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# 2.  RF hyperparameter patch
# ─────────────────────────────────────────────────────────────────────────────

def _patch_rf_params(n_estimators: int, min_samples_leaf: int, max_features):
    """
    Override the RF constructor defaults in the module by replacing train_rf.
    Uses **kwargs to absorb and ignore the defaults passed by rf_studentt.
    """
    current = getattr(_rf_mod, '_rf_hp_tag', None)
    tag     = (n_estimators, min_samples_leaf, max_features)
    if current == tag:
        return

    def _patched_train_rf(X_env, y, **kwargs):
        from sklearn.ensemble import RandomForestRegressor
        rf = RandomForestRegressor(
            n_estimators    = n_estimators,     # Forced from Optuna
            max_features    = max_features,     # Forced from Optuna
            min_samples_leaf= min_samples_leaf, # Forced from Optuna
            random_state    = kwargs.get('random_state', 42),
            n_jobs          = -1,
        )
        rf.fit(X_env, y)
        return rf

    _rf_mod.train_rf   = _patched_train_rf
    _rf_mod._rf_hp_tag = tag
    print(f"  [HPO] RF params → n_est={n_estimators} min_leaf={min_samples_leaf} max_feat={max_features}")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_data(isotopes: list, env_vars_list: list):
    samples = pd.read_csv(DATA_PATH)
    samples.columns = samples.columns.str.strip()
    samples = samples.replace("NA", np.nan)

    for col in isotopes + ["Latitude", "Longitude"] + env_vars_list:
        if col in samples.columns:
            samples[col] = pd.to_numeric(
                samples[col].astype(str).str.strip(), errors="coerce"
            ).astype(float)

    env_df = pd.read_csv(GRID_PATH)
    env_df.columns = env_df.columns.str.strip()
    for col in env_vars_list:
        if col in env_df.columns:
            env_df[col] = pd.to_numeric(
                env_df[col].astype(str).str.strip(), errors="coerce"
            ).astype(float)

    env_mb = env_df.memory_usage(deep=True).sum() / 1e6
    print(f"  env_df shape: {env_df.shape}  ({env_mb:.1f} MB)")
    return samples, env_df


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Memory cleanup
# ─────────────────────────────────────────────────────────────────────────────

def _free_memory(*objects):
    for obj in objects:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Optuna objective
# ─────────────────────────────────────────────────────────────────────────────

class RFGPRObjective:
    """
    Callable Optuna objective for the RF + GPR Student-t pipeline.

    Every trial:
      1. Samples all hyperparameters.
      2. Patches module-level nu and RF constructor.
      3. Runs K-fold CV using the pipeline's run_RF_gpr_pipeline.
      4. Returns mean MAP Haversine distance (km) across folds.
    """

    def __init__(
        self,
        samples_df    : pd.DataFrame,
        env_df        : pd.DataFrame,
        isotopes      : list,
        env_vars_list : list,
        n_cv_folds    : int = 5,
        output_dir    : str = "output/RF_GPR//optimization",
    ):
        self.samples_df    = samples_df
        self.env_df        = env_df
        self.isotopes      = isotopes
        self.env_vars_list = env_vars_list
        self.n_cv_folds    = n_cv_folds
        self.output_dir    = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # ──────────────────────────────────────────────────────────────────────
    def __call__(self, trial: optuna.Trial) -> float:

        # ── 1. Sample hyperparameters ──────────────────────────────────────
        # GP
        lr_val     = trial.suggest_float("lr",        1e-4, 0.5,  log=True)
        n_iters    = trial.suggest_int  ("n_iters",   10,   150,  step=10)
        noise_init = trial.suggest_float("noise_init",1e-4, 1.0,  log=True)
        matern_nu  = trial.suggest_categorical("matern_nu", [1.5, 2.5])

        # RF
        rf_n_est   = trial.suggest_int("rf_n_estimators",  50,  600, step=50)
        rf_min_lf  = trial.suggest_int("rf_min_samples_leaf", 1, 20)
        rf_max_ft  = trial.suggest_categorical(
            "rf_max_features", ["sqrt", "log2", 0.5, 0.8]
        )

        # Pipeline
        spearman_thr = trial.suggest_float(
            "spearman_threshold",    0.0, 0.5, step=0.05
        )
        corr_thr = trial.suggest_float(
            "correlation_threshold", .8, 0.99, step=0.05
        )

        trial.set_user_attr("device",               str(device))
        trial.set_user_attr("grid_resolution_used", HPO_GRID_RESOLUTION)

        # ── 2. Patch module-level hyperparameters ─────────────────────────
        _patch_matern_nu(matern_nu)
        _patch_rf_params(rf_n_est, rf_min_lf, rf_max_ft)

        # ── 3. K-fold CV ──────────────────────────────────────────────────
        from Timbertracing_Thesis.PIPELINE_SPEARMAN import ProvenanceRunner

        kf = KFold(
            n_splits=self.n_cv_folds, shuffle=True,
            random_state=trial.number % 10
        )
        fold_distances = []

        for fold, (train_idx, test_idx) in enumerate(kf.split(self.samples_df)):
            fold_train = self.samples_df.iloc[train_idx].reset_index(drop=True)
            fold_test  = self.samples_df.iloc[test_idx].reset_index(drop=True)

            runner  = None
            results = None

            try:
                runner = ProvenanceRunner(
                    n_iters_override               = n_iters,
                    lr_override                    = lr_val,
                    noise_init_override            = noise_init,
                    use_env_var_override           = True,
                    spearman_threshold_override    = spearman_thr,
                    main_method_override           = "RF_GPR",
                    run_name                       = self.output_dir,
                    correlation_threshold_override = corr_thr,
                )

                fold_train_s, fold_test_s, env_s, env_cols_out, _ = \
                    runner.standardizer(fold_train.copy(), fold_test.copy())

                env_cols_for_pipeline = (
                    env_cols_out if isinstance(env_cols_out, dict)
                    else (env_cols_out or ENV_VARS)
                )

                # Re-apply patches after ProvenanceRunner import side-effects
                _patch_matern_nu(matern_nu)
                _patch_rf_params(rf_n_est, rf_min_lf, rf_max_ft)

                results = run_RF_gpr_pipeline(
                    samples_df             = fold_train_s,
                    isotopes               = self.isotopes,
                    env_df                 = env_s,
                    env_columns            = env_cols_for_pipeline,
                    test_samples_df        = fold_test_s,
                    outfile                = self.output_dir,
                    use_environmental_vars = True,
                    grid_resolution        = HPO_GRID_RESOLUTION,
                    n_iters                = n_iters,
                    completeness_required  = 0,
                    lr                     = lr_val,
                    plot_isoscapes_flag    = False,
                    bbox                   = BBOX,
                    prior_type             = "flat",
                    verbose                = False,
                    mean                   = "constant",
                    plot_hpd               = False,
                )

                if not results:
                    print(f"  [Trial {trial.number:03d} | Fold {fold+1}] "
                          f"No results returned.")
                    continue

                dists = [
                    v["distance_km"]
                    for v in results.values()
                    if isinstance(v, dict)
                    and np.isfinite(v.get("distance_km", np.nan))
                ]
                if dists:
                    fold_distances.append(float(np.mean(dists)))
                    print(
                        f"  [Trial {trial.number:03d} | Fold {fold+1}] "
                        f"mean_dist={np.mean(dists):.2f} km  (n={len(dists)})"
                    )

            except Exception as exc:
                print(f"  [Trial {trial.number:03d} | Fold {fold+1}] FAILED: {exc}")

            finally:
                _free_memory(runner, results, fold_train, fold_test)

        # ── 4. Aggregate ──────────────────────────────────────────────────
        if not fold_distances:
            raise optuna.exceptions.TrialPruned()

        mean_dist = float(np.mean(fold_distances))
        trial.set_user_attr("fold_distances",    fold_distances)
        trial.set_user_attr("n_folds_completed", len(fold_distances))

        print(
            f"[Trial {trial.number:03d}] "
            f"lr={lr_val:.4f}  n_iters={n_iters}  nu={matern_nu}  "
            f"rf_est={rf_n_est}  rf_leaf={rf_min_lf}  rf_feat={rf_max_ft}  "
            f"spearman={spearman_thr:.2f}  corr={corr_thr:.2f}  "
            f"noise={noise_init:.4f}  "
            f"→  mean_dist={mean_dist:.2f} km  "
            f"({len(fold_distances)}/{self.n_cv_folds} folds)"
        )
        return mean_dist


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Study runner
# ─────────────────────────────────────────────────────────────────────────────

def run_study(
    n_trials   : int       = 60,
    n_jobs     : int       = 1,
    study_name : str       = "rf_gpr_provenance",
    storage    : str|None  = None,
    output_dir : str       = "output/RF_GPR_HPO",
    n_cv_folds : int       = 5,
):
    isotopes      = _extract_features()
    env_vars_list = ENV_VARS

    print("Loading data …")
    samples_df, env_df = load_data(isotopes, env_vars_list)
    print(f"  {len(samples_df)} samples  |  {len(isotopes)} isotopes")

    objective = RFGPRObjective(
        samples_df    = samples_df,
        env_df        = env_df,
        isotopes      = isotopes,
        env_vars_list = env_vars_list,
        n_cv_folds    = n_cv_folds,
        output_dir    = output_dir,
    )

    sampler = TPESampler(
        seed              = 42,
        n_startup_trials  = max(10, n_trials // 5),
        multivariate      = True,
        consider_magic_clip = True,
    )

    study = optuna.create_study(
        study_name     = study_name,
        direction      = "minimize",
        sampler        = sampler,
        storage        = storage,
        load_if_exists = True,
    )

    # Warm-start with sensible defaults
    study.enqueue_trial({
        "lr":                    DEFAULT_LR,
        "n_iters":               DEFAULT_N_ITERS,
        "noise_init":            0.1,
        "matern_nu":             2.5,
        "rf_n_estimators":       400,
        "rf_min_samples_leaf":   9,
        "rf_max_features":       "sqrt",
        "spearman_threshold":    0.2,
        "correlation_threshold": 0.5,
    })

    study.optimize(
        objective,
        n_trials          = n_trials,
        n_jobs            = n_jobs,
        show_progress_bar = True,
        catch             = (RuntimeError, ValueError),
    )

    # ── Results ──────────────────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("OPTIMISATION COMPLETE")
    print("═" * 60)
    best = study.best_trial
    print(f"Best trial  : #{best.number}")
    print(f"Best value  : {best.value:.4f} km (mean MAP distance)")
    print("Best params :")
    for k, v in best.params.items():
        print(f"   {k:<28s} = {v}")

    os.makedirs(output_dir, exist_ok=True)

    trials_df  = study.trials_dataframe()
    trials_csv = os.path.join(output_dir, "optuna_trials.csv")
    trials_df.to_csv(trials_csv, index=False)
    print(f"\nAll trials → {trials_csv}")

    best_cfg  = {"best_value_km": best.value, **best.params}
    best_json = os.path.join(output_dir, "best_params.json")
    with open(best_json, "w") as f:
        json.dump(best_cfg, f, indent=2)
    print(f"Best params → {best_json}")

    # ── Summary plots ─────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(20, 5))

        # Param importances
        ax = axes[0]
        importances = optuna.importance.get_param_importances(study)
        ax.barh(list(importances.keys()), list(importances.values()),
                color="steelblue")
        ax.set_xlabel("Importance")
        ax.set_title("Hyperparameter Importance")
        ax.invert_yaxis()

        # Optimisation history
        ax = axes[1]
        trial_nums  = [t.number for t in study.trials if t.value is not None]
        trial_vals  = [t.value  for t in study.trials if t.value is not None]
        best_so_far = np.minimum.accumulate(trial_vals)
        ax.plot(trial_nums, trial_vals,  "o", alpha=0.4, color="gray",
                ms=4, label="Trial")
        ax.plot(trial_nums, best_so_far, "-", color="red",
                lw=2, label="Best so far")
        ax.set_xlabel("Trial")
        ax.set_ylabel("Mean MAP distance (km)")
        ax.set_title("Optimisation History")
        ax.legend()

        # Parallel-coordinate plot (top-10 trials)
        ax = axes[2]
        top_df     = trials_df.nsmallest(10, "value")
        param_cols = [c for c in top_df.columns if c.startswith("params_")]
        for _, row in top_df.iterrows():
            ys = [
                row[c] if pd.api.types.is_numeric_dtype(trials_df[c])
                else list(trials_df[c].unique()).index(row[c])
                for c in param_cols
            ]
            ax.plot(range(len(ys)), ys, marker="o", alpha=0.6, lw=1)
        ax.set_xticks(range(len(param_cols)))
        ax.set_xticklabels(
            [c.replace("params_", "") for c in param_cols],
            rotation=45, ha="right", fontsize=7,
        )
        ax.set_title("Top-10 Trials (Parallel Coords)")

        plt.tight_layout()
        fig_path = os.path.join(output_dir, "optuna_summary.png")
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Summary plot → {fig_path}")

    except Exception as e:
        print(f"[WARN] Could not generate plots: {e}")

    return study


# ─────────────────────────────────────────────────────────────────────────────
# 7.  CLI entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Optuna HPO for RF + GPR Student-t provenance model"
    )
    parser.add_argument("--n-trials",   type=int, default=60,
                        help="Total Optuna trials (default 60)")
    parser.add_argument("--n-jobs",     type=int, default=1,
                        help="Parallel trials (default 1)")
    parser.add_argument("--n-folds",    type=int, default=5,
                        help="K-fold CV folds per trial (default 10)")
    parser.add_argument("--storage",    type=str, default=None,
                        help="Optuna storage URI, e.g. sqlite:///optuna.db")
    parser.add_argument("--study-name", type=str, default="rf_gpr_provenance")
    parser.add_argument("--output-dir", type=str, default="output/RF_GPR_HPO")
    parser.add_argument("--hpo-grid",   type=int, default=HPO_GRID_RESOLUTION,
                        help=f"Grid resolution during HPO "
                             f"(default {HPO_GRID_RESOLUTION}; "
                             f"full={GRID_RESOLUTION} at inference)")
    args = parser.parse_args()

    HPO_GRID_RESOLUTION = args.hpo_grid

    run_study(
        n_trials   = args.n_trials,
        n_jobs     = args.n_jobs,
        study_name = args.study_name,
        storage    = args.storage,
        output_dir = args.output_dir,
        n_cv_folds = args.n_folds,
    )