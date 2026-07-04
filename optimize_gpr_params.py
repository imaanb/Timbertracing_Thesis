"""
optimize_gpr_hyperparams.py
============================
Optuna-based hyperparameter optimization for the GP provenance model.

Handles mixed search spaces:
  - Continuous : lr, noise_init
  - Discrete   : n_iters (int)
  - Categorical: matern_nu, use_env_var, spearman_threshold

Objective: minimise mean MAP Haversine distance (km) over held-out test samples.

Architecture: ApproximateGP (VariationalELBO) + StudentTLikelihood per isotope.
KDE likelihood path removed — Student-t handles heavy tails automatically.

Memory fixes applied
---------------------
  1. Explicit `del` + `gc.collect()` + `torch.cuda.empty_cache()` after every fold
  2. Grid resolution capped at HPO_GRID_RESOLUTION during search
  3. _patch_matern_nu guard — avoids re-wrapping closures every fold
  4. env_df size logged on startup so you can catch large grids early

Usage
-----
    python optimize_gpr_hyperparams.py            # 60 trials
    python optimize_gpr_hyperparams.py --n-trials 100 --n-jobs 4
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


# ── Import project modules ────────────────────────────────────────────────────
sys.path.append('..')
from Timbertracing_Thesis.config import (
    LAT_MAX, LAT_MIN, LON_MAX, LON_MIN,
    GRID_RESOLUTION, GRID_PATH, DATA_PATH,
    FEATURE_TYPES, FEATURES_DICT,
    USE_ENV_VAR, ENV_VARS,
    GPR_N_ITERS as DEFAULT_N_ITERS,
    GPR_LR as DEFAULT_LR,
    PLOT_HPD as plot_hpd, VERBOSE as verbose, GPR_MEAN as mean,
)
from gpu_gpr import run_gpr_pipeline, _extract_features

BBOX = (LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── During HPO use a coarser grid to cut memory usage dramatically ────────────
HPO_GRID_RESOLUTION = 100
_MATERN_NU = 2.5  # overridden by optimizer; read by SingleIsoGPModel


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Data loading helpers  (run once, reused across trials)
# ─────────────────────────────────────────────────────────────────────────────

def load_data(isotopes: list, env_vars_list: list):
    """Load, clean and return (samples_df, env_df)."""
    samples = pd.read_csv(DATA_PATH)
    samples.columns = samples.columns.str.strip()
    samples = samples.replace("NA", np.nan)
    samples = samples.replace(r'^\s*NA\s*$', np.nan, regex=True)  # ← add this for ' NA   '


    numeric_cols = isotopes + ["Latitude", "Longitude"] + env_vars_list
    for col in numeric_cols:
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
    print(f"  env_df shape: {env_df.shape}  ({env_mb:.1f} MB in memory)")

    return samples, env_df


def scale_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    env_df: pd.DataFrame,
    isotopes: list,
    env_vars_list: list,
    use_env: bool,
):
    """Standard-scale isotopes (and env vars if used). Returns copies."""
    train = train_df.copy()
    test  = test_df.copy()
    env   = env_df.copy()

    if use_env:
        for col in env_vars_list:
            if col not in env.columns:
                continue
            scaler = StandardScaler()
            scaler.fit(env[[col]])
            env[col] = scaler.transform(env[[col]])
            if col in train.columns:
                train[col] = scaler.transform(train[[col]])
            if col in test.columns:
                test[col] = scaler.transform(test[[col]])

    for iso in isotopes:
        if iso not in train.columns:
            continue
        vals = train[iso].dropna().values.reshape(-1, 1)
        if len(vals) < 2:
            continue
        scaler = StandardScaler()
        scaler.fit(vals)
        train[iso] = scaler.transform(train[[iso]])
        if iso in test.columns:
            test[iso] = scaler.transform(test[[iso]])

    return train, test, env


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Monkey-patching helper  (updated for ApproximateGP + StudentTLikelihood)
# ─────────────────────────────────────────────────────────────────────────────

def _patch_matern_nu(nu: float):
    """
    Override the Matern nu used in SingleIsoGPModel (ApproximateGP version).

    Guards against re-wrapping __init__ on every fold call to avoid
    growing closure chains leaking memory across trials.
    """
    import gpu_gpr as _mod

    if getattr(_mod.SingleIsoGPModel, '_current_nu', None) == nu:
        return

    def patched_init(self, inducing_points, n_coords=2, p_atm=0, mean="constant"):
        var_dist     = gpytorch.variational.CholeskyVariationalDistribution(
            inducing_points.size(0)
        )
        var_strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, var_dist, learn_inducing_locations=True
        )
        gpytorch.models.ApproximateGP.__init__(self, var_strategy)

        input_dim = inducing_points.shape[1]
        if mean == "constant":
            self.mean_module = gpytorch.means.ConstantMean()
        else:
            self.mean_module = gpytorch.means.LinearMean(input_size=input_dim)

        
        import sys as _sys
        _nu = getattr(_sys.modules[__name__], '_MATERN_NU', 2.5)
        matern = gpytorch.kernels.MaternKernel(nu=_nu, ard_num_dims=2, active_dims=[0, 1])
        
        matern = gpytorch.kernels.ScaleKernel(matern)
        matern.base_kernel.lengthscale_constraint = gpytorch.constraints.Interval(0.01, 5.0)


        if p_atm > 0:
            atm_active = list(range(n_coords, n_coords + p_atm))
            atm_kernel = _mod.PerFeatureLinearKernel(
                num_dimensions=p_atm, active_dims=atm_active
            )
            atm_kernel.register_constraint(
                    "raw_weights",
                    gpytorch.constraints.Interval(1e-4, 1)
                )
            self.covar_module = matern + atm_kernel
        else:
            self.covar_module = matern

    def patched_forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )

    _mod.SingleIsoGPModel.__init__   = patched_init
    _mod.SingleIsoGPModel.forward    = patched_forward
    _mod.SingleIsoGPModel._current_nu = nu


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Memory cleanup helper
# ─────────────────────────────────────────────────────────────────────────────

def _free_memory(*objects):
    """Delete references, run gc, and flush GPU cache."""
    for obj in objects:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Optuna objective
# ─────────────────────────────────────────────────────────────────────────────

class GPRObjective:
    """
    Callable objective for Optuna.

    Parameters suggested per trial
    ───────────────────────────────
    Continuous
        lr                     float [1e-4, 0.5]   log-uniform
        noise_init             float [1e-4, 1.0]   log-uniform
        spearman_threshold     float [0.0,  0.5]   step=0.05
        correlation_threshold  float [0.0,  0.9]   step=0.1

    Integer
        n_iters          int   [10, 150]            step=10

    Categorical
        matern_nu        float {0.5, 1.5, 2.5}

    """

    def __init__(
        self,
        samples_df: pd.DataFrame,
        env_df: pd.DataFrame,
        isotopes: list,
        env_vars_list: list,
        
        n_cv_folds: int = 5,
        n_test_samples: int = 20,
        output_dir: str = f"output/gpr/optimization/{FEATURE_TYPES}/{'env' if USE_ENV_VAR else 'env_False'}",
    ):
        self.samples_df     = samples_df
        self.env_df         = env_df
        self.isotopes       = isotopes
        self.env_vars_list  = env_vars_list
        self.n_cv_folds     = n_cv_folds
        self.n_test_samples = n_test_samples
        self.output_dir     = output_dir
        self.base_seed = 42
        kf = KFold(n_splits=self.n_cv_folds, shuffle=True, random_state=self.base_seed)
        self.splits = list(kf.split(self.samples_df))
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    def __call__(self, trial: optuna.Trial) -> float:

        # ── 1. Sample hyperparameters ─────────────────────────────────────
        lr_val                = trial.suggest_float("lr", 1e-4, 0.5, log=True)
        n_iters_val           = trial.suggest_int("n_iters", 10, 150, step=10)
        matern_nu             = trial.suggest_categorical("matern_nu", [1.5, 2.5])
        noise_init            = trial.suggest_float("noise_init", 1e-4, 1.0, log=True)
        spearman_thr          = trial.suggest_float("spearman_threshold", 0.0, 0.5, step=0.05)
        correlation_threshold = trial.suggest_float("correlation_threshold", 0.9, 0.997, step=0.01)

        use_env   = True
        grid_res  = HPO_GRID_RESOLUTION
        mean_type = "constant"

        # variance penalty strength (tune if needed)
        lambda_var = 0.3

        # number of CV repeats (2–3 is sweet spot)
        n_repeats = 2

        trial.set_user_attr("device", str(device))
        trial.set_user_attr("grid_resolution_used", grid_res)

        # ── 2. Patch kernel ───────────────────────────────────────────────
        _patch_matern_nu(matern_nu)

        from Timbertracing_Thesis.PIPELINE_SPEARMAN import ProvenanceRunner

        all_distances = []

        # ── 3. Repeated CV ────────────────────────────────────────────────
        for repeat in range(n_repeats):

            # shift seed per repeat (but keep base splits structure)
            rng_offset = self.base_seed + repeat * 1000

            for fold, (train_idx, test_idx) in enumerate(self.splits):

                fold_train = self.samples_df.iloc[train_idx].reset_index(drop=True)
                fold_test  = self.samples_df.iloc[test_idx].reset_index(drop=True)

                runner  = None
                results = None

                try:
                    runner = ProvenanceRunner(
                        n_iters_override               = n_iters_val,
                        lr_override                    = lr_val,
                        noise_init_override            = noise_init,
                        use_env_var_override           = use_env,
                        spearman_threshold_override    = spearman_thr,
                        main_method_override           = "GPR",
                        run_name                       = self.output_dir,
                        correlation_threshold_override = correlation_threshold,
                    )

                    fold_train_s, fold_test_s, env_s, env_cols_out, _ = runner.standardizer(
                        fold_train.copy(),
                        fold_test.copy(),
                        spearman_threshold=spearman_thr,
                    )

                    env_cols_for_pipeline = (
                        env_cols_out if not isinstance(env_cols_out, dict)
                        else env_cols_out
                    )

                    # re-patch (defensive)
                    _patch_matern_nu(matern_nu)

                    results = run_gpr_pipeline(
                        samples_df             = fold_train_s,
                        isotopes               = self.isotopes,
                        env_df                 = env_s,
                        env_columns            = env_cols_for_pipeline,
                        test_samples_df        = fold_test_s,
                        outfile                = self.output_dir,
                        use_environmental_vars = use_env,
                        grid_resolution        = grid_res,
                        n_iters                = n_iters_val,
                        completeness_required  = 0,
                        lr                     = lr_val,
                        plot_isoscapes_flag    = False,
                        bbox                   = BBOX,
                        prior_type             = "flat",
                        verbose                = False,
                        mean                   = mean_type,
                        plot_hpd               = False,
                        noise_init             = noise_init,
                        correlation_threshold  = correlation_threshold,
                    )

                    if not results:
                        continue

                    dists = [
                        v["distance_km"]
                        for v in results.values()
                        if isinstance(v, dict)
                        and np.isfinite(v.get("distance_km", np.nan))
                    ]

                    if dists:
                        fold_mean = float(np.mean(dists))
                        all_distances.append(fold_mean)

                        print(
                            f"[Trial {trial.number:03d} | R{repeat+1} F{fold+1}] "
                            f"{fold_mean:.2f} km"
                        )

                    # ── Optional pruning hook ───────────────────────
                    if len(all_distances) >= 3:
                        interim = float(np.mean(all_distances))
                        trial.report(interim, step=len(all_distances))
                        if trial.should_prune():
                            raise optuna.exceptions.TrialPruned()

                except Exception as exc:
                    print(f"[Trial {trial.number:03d} | R{repeat+1} F{fold+1}] FAILED: {exc}")

                finally:
                    _free_memory(runner, results, fold_train, fold_test)

        # ── 4. Aggregate ──────────────────────────────────────────────────
        if not all_distances:
            raise optuna.exceptions.TrialPruned()

        mean_dist = float(np.mean(all_distances))
        std_dist  = float(np.std(all_distances))
        median_dist = float(np.median(all_distances))

        # robust objective (mean + variance penalty)
        objective = mean_dist + lambda_var * std_dist

        trial.set_user_attr("mean_dist", mean_dist)
        trial.set_user_attr("std_dist", std_dist)
        trial.set_user_attr("median_dist", median_dist)
        trial.set_user_attr("n_evals", len(all_distances))

        print(
            f"[Trial {trial.number:03d}] "
            f"mean={mean_dist:.2f}  std={std_dist:.2f}  median={median_dist:.2f}  "
            f"→ obj={objective:.2f} km"
        )

        return objective


    # ─────────────────────────────────────────────────────────────────────────────
    # 5.  Study runner
    # ─────────────────────────────────────────────────────────────────────────────

def run_study(
    n_trials: int = 60,
    n_jobs: int = 1,
    study_name: str = "gpr_provenance",
    storage: str | None = None,
    output_dir: str = f"output/gpr/optimization/{FEATURE_TYPES}/{'env' if USE_ENV_VAR else 'env_False'}",
    n_test_samples: int = 15,
):
    isotopes      = _extract_features()
    env_vars_list = ENV_VARS

    print("Loading data …")
    samples_df, env_df = load_data(isotopes, env_vars_list)
    

    objective = GPRObjective(
        samples_df     = samples_df,
        env_df         = env_df,
        isotopes       = isotopes,
        env_vars_list  = env_vars_list,
        n_test_samples = n_test_samples,
        output_dir     = output_dir,
    )

    sampler = TPESampler(
        seed=12,
        n_startup_trials=max(10, n_trials // 5),
        multivariate=True,
        consider_magic_clip=True,
    )

    study = optuna.create_study(
        study_name     = study_name,
        direction      = "minimize",
        sampler        = sampler,
        storage        = storage,
        load_if_exists = True,
    )

    # Warm-start with known-good defaults
    study.enqueue_trial({
        "lr":                    DEFAULT_LR,
        "n_iters":               DEFAULT_N_ITERS,
        "matern_nu":             1.5,
        "noise_init":            0.1,
        "spearman_threshold":    0,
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

    completed = [t for t in study.trials 
                if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        print("[ERROR] No trials completed successfully.")
        return study   # return study object so run_one doesn't crash on None

    best = study.best_trial
    print(f"Best trial  : #{best.number}")    
    print(f"Best trial  : #{best.number}")
    print(f"Best value  : {best.value:.4f} km (mean MAP distance)")
    print("Best params :")
    for k, v in best.params.items():
        print(f"   {k:<25s} = {v}")

    # ── Save results ─────────────────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)

    trials_df  = study.trials_dataframe()
    trials_csv = os.path.join(output_dir, "optuna_trials.csv")
    trials_df.to_csv(trials_csv, index=False)
    print(f"\nAll trials saved → {trials_csv}")

    best_cfg  = {"best_value_km": best.value, **best.params}
    best_json = os.path.join(output_dir, "best_params.json")
    with open(best_json, "w") as f:
        json.dump(best_cfg, f, indent=2)
    print(f"Best params saved → {best_json}")

    # ── Summary plots ────────────────────────────────────────────────────────
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Param importances
        ax = axes[0]
        importances = optuna.importance.get_param_importances(study)
        names  = list(importances.keys())
        values = list(importances.values())
        ax.barh(names, values, color="steelblue")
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
        ax.grid(True, alpha=0.3)    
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
        print(f"Summary plot saved → {fig_path}")

    except Exception as e:
        print(f"[WARN] Could not generate plots: {e}")

    return study


# ─────────────────────────────────────────────────────────────────────────────
# 6.  CLI entry-point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Optuna HPO for GP provenance model (Student-t / ApproximateGP)"
    )
    parser.add_argument("--n-trials",   type=int, default=1,
                        help="Total Optuna trials (default 60)")
    parser.add_argument("--n-jobs",     type=int, default=1,
                        help="Parallel trials (default 1; be careful with GPU)")
    parser.add_argument("--n-test",     type=int, default=15,
                        help="Held-out test samples per trial (default 15)")
    parser.add_argument("--storage",    type=str, default=None,
                        help="Optuna storage URI, e.g. sqlite:///optuna.db")
    parser.add_argument("--study-name", type=str, default="gpr_provenance")
    parser.add_argument("--output-dir", type=str, default=F"output/gpr/optimization/{FEATURE_TYPES}/{'env' if USE_ENV_VAR else 'env_False'}")
    parser.add_argument("--hpo-grid",   type=int, default=HPO_GRID_RESOLUTION,
                        help=f"Grid resolution during HPO (default {HPO_GRID_RESOLUTION}; "
                             f"full={GRID_RESOLUTION} used only at inference)")
    args = parser.parse_args()

    HPO_GRID_RESOLUTION = args.hpo_grid

    run_study(
        n_trials       = args.n_trials,
        n_jobs         = args.n_jobs,
        study_name     = args.study_name,
        storage        = args.storage,
        output_dir     = args.output_dir,
        n_test_samples = args.n_test,
    )