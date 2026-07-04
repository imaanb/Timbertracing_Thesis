"""
run_hpo_all_feature_types.py
=============================
Runs the Optuna HPO pipeline sequentially for each FEATURE_TYPES value:
    "isotope", "chemical", "genetic"

Each run gets its own:
  - output directory
  - Optuna study name
  - best_params.json + optuna_trials.csv + optuna_summary.png

Usage
-----
    python run_hpo_all_feature_types.py
    python run_hpo_all_feature_types.py --n-trials 80 --n-jobs 1 --storage sqlite:///optuna.db
"""

import argparse
import importlib
import sys
import os
import json
import gc
import traceback
import torch


FEATURE_TYPES_OPTIONS = [ "isotope",  "genetic", "chemical"]


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def patch_config(feature_type: str):
    import Timbertracing_Thesis.config as cfg

    cfg.FEATURE_TYPES = [feature_type]   # ← wrap in list, not bare string

    for mod_name in list(sys.modules.keys()):
        mod = sys.modules[mod_name]
        if hasattr(mod, "FEATURE_TYPES") and mod_name != "config":
            mod.FEATURE_TYPES = [feature_type]   # ← same here

        if hasattr(mod, "FEATURE_TYPES_OPTIONS"):
            pass  # leave this file alone

    print(f"\n[CONFIG] FEATURE_TYPES patched → '{feature_type}'")


def run_one(feature_type: str, args: argparse.Namespace) -> dict | None:
    """
    Run the full HPO study for a single feature_type.
    Returns the best trial params dict, or None on failure.
    """
    print("\n" + "═" * 70)
    print(f"  STARTING HPO  |  feature_type = '{feature_type}'")
    print("═" * 70)

    patch_config(feature_type)

    # Force-reload the HPO module so it re-imports config values
    if "optimize_gpr_hyperparams" in sys.modules:
        del sys.modules["optimize_gpr_hyperparams"]

    import inspect
    import Timbertracing_Thesis.optimize_gpr_params as hpo_mod
    src = inspect.getsource(hpo_mod.GPRObjective.__call__)
    print("spearman_thr passed:" , "spearman_threshold=spearman_thr" in src)


    use_env_tag = "env" if hpo_mod.USE_ENV_VAR else "env_False"
    output_dir  = os.path.join(
        "output", "gpr", "optimization", feature_type, use_env_tag
    )
    study_name  = f"gpr_provenance_{feature_type}"

    try:
        study = hpo_mod.run_study(
            n_trials       = args.n_trials,
            n_jobs         = args.n_jobs,
            study_name     = study_name,
            storage        = args.storage,
            output_dir     = output_dir,
            n_test_samples = args.n_test,
        )

        completed = [t for t in study.trials
                    if t.state == hpo_mod.optuna.trial.TrialState.COMPLETE]
        if not completed:
            print(f"[SKIP] No completed trials for '{feature_type}'")
            return None

        best = {
            "feature_type":  feature_type,
            "best_value_km": study.best_trial.value,
            **study.best_trial.params,
        }
        return best

    except Exception as e:
        print(f"[ERROR] HPO failed for '{feature_type}': {e}")
        traceback.print_exc()   
        return None

    finally:
        # Clean up between runs
        free_memory()

            # Wipe all project modules, not just the two
        to_delete = [
            mod_name for mod_name in sys.modules
            if any(mod_name.startswith(m) for m in [
                "optimize_gpr_hyperparams",
                "gpu_gpr",
                "PIPELINE_SPEARMAN",
                "config",
                "data_prep",
                "gpr_speedup_gpu",
            ])
        ]
        for mod_name in to_delete:
            sys.modules.pop(mod_name, None)
        
        print(f"[CLEANUP] Removed {len(to_delete)} cached modules")


def main():
    parser = argparse.ArgumentParser(
        description="Run Optuna GPR HPO for all FEATURE_TYPES sequentially."
    )
    parser.add_argument("--n-trials",    type=int,  default=60)
    parser.add_argument("--n-jobs",      type=int,  default=1)
    parser.add_argument("--n-test",      type=int,  default=15)
    parser.add_argument("--storage",     type=str,  default=None,
                        help="Optuna storage URI, e.g. sqlite:///optuna.db")
    parser.add_argument("--feature-types", nargs="+",
                        default=FEATURE_TYPES_OPTIONS,
                        choices=FEATURE_TYPES_OPTIONS,
                        help="Subset of feature types to run (default: all)")
    args = parser.parse_args()

    all_results = {}

    for ft in args.feature_types:
        result = run_one(ft, args)
    
        if result is not None:
            all_results[ft] = result

    # ── Summary across all runs ───────────────────────────────────────────────
    print("\n" + "═" * 70)
    print("ALL RUNS COMPLETE — SUMMARY")
    print("═" * 70)

    if not all_results:
        print("No successful runs.")
        return

    for ft, res in all_results.items():
        print(f"\n  [{ft}]  best MAP dist = {res['best_value_km']:.2f} km")
        for k, v in res.items():
            if k not in ("feature_type", "best_value_km"):
                print(f"    {k:<25s} = {v}")

    # Save combined summary
    os.makedirs("output/gpr/optimization", exist_ok=True)
    summary_path = "output/gpr/optimization/all_best_params.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nCombined summary saved → {summary_path}")


if __name__ == "__main__":
    main()