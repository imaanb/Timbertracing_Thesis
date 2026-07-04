# provenance_RF_GPR_gpu.py
# RF mean function + spatial GPR on residuals — GPU-optimized with honest diagnostics
#
# Architecture (per isotope):
#   1. Random Forest trained on env vars  ->  Y_rf  (non-linear drift)
#   2. GP trained on residuals (Y - Y_rf) with spatial Matern kernel + Student-t likelihood
#   3. Prediction = RF(env_grid) + GP_residual(coords_grid)
#
# Diagnostic improvements (test_for_fit flag):
#   - When test_for_fit=True, residual diagnostics (normality tests, Student-t KS)
#     are computed from K-fold cross-validated out-of-sample residuals
#   - CV residuals are collected BEFORE final model training to avoid overfitting bias
#   - The final deployed model is still trained on all data

import os
import traceback
import numpy as np
import pandas as pd
import torch
import gpytorch
from scipy.stats import normaltest, t
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
import pyproj
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from linear_operator.utils.errors import NotPSDError
import time
from functools import wraps
import sys as _sys
import pickle
import geopandas as gpd
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from shapely.geometry import Point
import math
from haversine import haversine, Unit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rfgpr_speedup_gpu import apply_speedups
apply_speedups(_sys.modules[__name__])
from scipy.stats import kstest, t
from sklearn.cluster import KMeans
from gpu_gpr import save_3panel_map

from Timbertracing_Thesis.config import (
    LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, GRID_RESOLUTION, DATA_PATH,
    ENV_VARS, FEATURES_DICT, FEATURE_TYPES, OUTPUT_FILE,
    GPR_N_ITERS, GPR_LR, PLOT_ISOSCAPES, PRIOR_TYPE, USE_ENV_VAR, VERBOSE,
    PLOT_HPD, GPR_NOISE_INIT, GRID_PATH, DROP_CORRELATION, CORRELATION_THRESHOLD
)
from Timbertracing_Thesis.studentt_gpr import build_land_mask_natural_earth, drop_correlated_features
import matplotlib.tri as mtri
import warnings
from tqdm import tqdm
from scipy.stats import normaltest, kstest, shapiro, t as scipy_t

warnings.filterwarnings("ignore", category=UserWarning)

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("output/gpr", exist_ok=True)

BBOX = (LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if device.type == "cuda":
    # Let cuDNN auto-tune the fastest convolution kernel for fixed input sizes
    torch.backends.cudnn.benchmark = True
    # TF32 gives ~3× throughput over full FP32 on Turing Tensor Cores with
    # negligible accuracy loss for GP training
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[GPU] Using {torch.cuda.get_device_name(0)}")
    print(f"[GPU] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("[GPU] CUDA not available — running on CPU")

NORMALITY_ALPHA = 0.05
_PREDICT_BATCH_SIZE = 8000
print(f"[GPU] Using {torch.cuda.get_device_name(0)}")



# ---------------------------------------------------------------------------
# GP model — spatial only, Student-t likelihood
# ---------------------------------------------------------------------------
class SingleIsoGPModel(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points, mean='constant', matern_nu=1.5):
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
            inducing_points.size(0)
        )
        variational_strategy = gpytorch.variational.VariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=True,
        )
        super().__init__(variational_strategy)

        if mean == "constant":
            self.mean_module = gpytorch.means.ConstantMean()
        else:
            self.mean_module = gpytorch.means.ZeroMean()

        matern = gpytorch.kernels.MaternKernel(nu=matern_nu, ard_num_dims=2)  # ← parameterised
        self.covar_module = gpytorch.kernels.ScaleKernel(matern)

    def forward(self, x):
        mean_x  = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


# ---------------------------------------------------------------------------
# GP training
# ---------------------------------------------------------------------------
def train_single_gp(train_x, train_y, mean, n_iters=300, lr=0.05,
                    noise_init=None, matern_nu=1.5, verbose=False):
    if train_x.shape[0] < 3:
        if verbose:
            print("Not enough training points for GP (need >=3). Skipping.")
        return None, None, []

    likelihood = gpytorch.likelihoods.StudentTLikelihood(
        deg_free_constraint=gpytorch.constraints.Interval(2.1, 30.0)
    ).to(device)

    with torch.no_grad():
        likelihood.deg_free.fill_(4.0)
        if noise_init is not None:                          # ← seed noise
            likelihood.noise = noise_init

    n_inducing     = min(200, train_x.shape[0])
    kmeans         = KMeans(n_clusters=n_inducing).fit(train_x.cpu().numpy())
    inducing_points = torch.from_numpy(kmeans.cluster_centers_).float().to(device)

    model = SingleIsoGPModel(
        inducing_points, mean=mean, matern_nu=matern_nu   # ← pass nu
    ).to(device)
    model.train()
    likelihood.train()

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(likelihood.parameters()), lr=lr
    )
    mll = gpytorch.mlls.VariationalELBO(
        likelihood, model, num_data=train_y.size(0), beta=0.5
    )
    loss_history = []

    with gpytorch.settings.cholesky_jitter(1e-3):
        for i in range(n_iters):
            optimizer.zero_grad()
            output = model(train_x)
            loss   = -mll(output, train_y)
            loss.backward()
            optimizer.step()
            loss_history.append(loss.item())

        if verbose and (i % max(1, n_iters // 10) == 0 or i == n_iters - 1):
            print(f"  Iter {i+1}/{n_iters} - Loss: {loss.item():.4f} "
                  f"| df: {likelihood.deg_free.item():.3f}")

    model.eval()
    likelihood.eval()
    return model, likelihood, loss_history


# ---------------------------------------------------------------------------
# Cross-validated residual computation (honest diagnostics)
# ---------------------------------------------------------------------------
def _compute_cv_residuals(X_coords_np, y_np, X_env_np, mean, n_iters, lr,
                           noise_init, matern_nu, verbose, n_folds=5):
    """
    Returns out-of-sample residuals via K-fold CV.
    Each fold trains RF (on env) + GP (on residuals) and predicts the held-out fold.
    Uses n_iters // 2 for fold models to keep wall time reasonable.
    """
    N = len(y_np)
    cv_residuals = np.full(N, np.nan, dtype=np.float32)

    min_train = 3
    if N < min_train + 1:
        if verbose:
            print(f"    [CV] Only {N} samples — cannot do CV, returning NaN residuals.")
        return cv_residuals

    actual_folds = min(n_folds, N - min_train)
    if actual_folds < 2:
        if verbose:
            print(f"    [CV] Dataset too small for {n_folds}-fold CV — returning NaN residuals.")
        return cv_residuals

    kf = KFold(n_splits=actual_folds, shuffle=True, random_state=42)
    fold_iters = max(50, n_iters // 2)

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_coords_np)):
        if verbose:
            print(f"    [CV] Fold {fold_idx + 1}/{actual_folds} "
                  f"— train {len(train_idx)}, val {len(val_idx)}")

        rf_model_fold = None
        residuals_train = y_np[train_idx]
        X_coords_train  = X_coords_np[train_idx]

        # ── RF on env ───────────────────────────────────────────────────────
        if X_env_np is not None and len(train_idx) >= 5:
            X_env_train = X_env_np[train_idx]
            valid_env   = ~np.isnan(X_env_train).any(axis=1)
            if valid_env.sum() >= 5:
                try:
                    rf_model_fold  = train_rf(X_env_train[valid_env], y_np[train_idx][valid_env])
                    rf_pred_train  = rf_model_fold.predict(X_env_train[valid_env])
                    residuals_train = y_np[train_idx].copy()
                    residuals_train[valid_env] -= rf_pred_train
                    X_coords_train  = X_coords_np[train_idx]
                except Exception as e:
                    if verbose:
                        print(f"    [CV] Fold {fold_idx + 1} RF error: {e} — GP-only fallback.")
                    rf_model_fold = None

        if len(X_coords_train) < min_train:
            continue

        try:
            X_tr_t = (torch.from_numpy(X_coords_train.astype(np.float32))
                      .pin_memory().to(device, non_blocking=True))
            y_tr_t = (torch.from_numpy(residuals_train.astype(np.float32))
                      .pin_memory().to(device, non_blocking=True))

            fold_model, fold_lik, _ = train_single_gp(
                X_tr_t, y_tr_t, mean='zero',
                n_iters=fold_iters, lr=lr,
                noise_init=noise_init, matern_nu=matern_nu,
                verbose=False,
            )

            if fold_model is None or fold_lik is None:
                continue

            # ── GP prediction on val coords ─────────────────────────────────
            X_val_coords = X_coords_np[val_idx].astype(np.float32)
            X_val_t = torch.from_numpy(X_val_coords).pin_memory().to(device, non_blocking=True)

            with torch.no_grad(), gpytorch.settings.fast_pred_var(), \
                 gpytorch.settings.cholesky_jitter(1e-3):
                pred   = fold_lik(fold_model(X_val_t))
                mu_val = pred.mean.cpu().numpy()
                if mu_val.ndim == 2:
                    mu_val = mu_val.mean(axis=0)

            # ── add RF drift back ───────────────────────────────────────────
            if rf_model_fold is not None and X_env_np is not None:
                X_env_val     = X_env_np[val_idx]
                valid_env_val = ~np.isnan(X_env_val).any(axis=1)
                if valid_env_val.any():
                    rf_pred_val = np.zeros(len(val_idx), dtype=np.float32)
                    rf_pred_val[valid_env_val] = rf_model_fold.predict(
                        X_env_val[valid_env_val]
                    ).astype(np.float32)
                    mu_val = mu_val + rf_pred_val

            cv_residuals[val_idx] = y_np[val_idx] - mu_val

        except (NotPSDError, RuntimeError, Exception) as e:
            if verbose:
                print(f"    [CV] Fold {fold_idx + 1} error: {e} — skipping.")
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()

    n_valid = np.sum(~np.isnan(cv_residuals))
    if verbose:
        print(f"    [CV] Collected {n_valid}/{N} valid out-of-sample residuals.")
    return cv_residuals


# ---------------------------------------------------------------------------
# Grid prediction
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_gp_on_grid(model_lik_tuple, rf_model, A_coords, U_grid=None, batch_size=_PREDICT_BATCH_SIZE):
    model, lik = model_lik_tuple
    n_grid = A_coords.shape[0]
    
    # RF drift
    if rf_model is not None and U_grid is not None:
        rf_pred_grid = rf_model.predict(U_grid).astype(np.float32)
    else:
        rf_pred_grid = np.zeros(n_grid, dtype=np.float32)
    
    if model is None or lik is None:
        return rf_pred_grid, np.full(n_grid, np.nan)
    
    means_gpu = torch.zeros(n_grid, device=device, dtype=torch.float32)
    vars_gpu = torch.zeros(n_grid, device=device, dtype=torch.float32)
    
    for i in range(0, n_grid, batch_size):
        end_idx = min(i + batch_size, n_grid)
        X_batch = torch.from_numpy(A_coords[i:end_idx].astype(np.float32)).to(device)
        
        with gpytorch.settings.fast_pred_var():
            pred = lik(model(X_batch))
            mean_t = pred.mean
            var_t = pred.variance
            if mean_t.ndim == 2:
                mean_t = mean_t.mean(dim=0)
                var_t = var_t.mean(dim=0)
            
            if hasattr(lik, "deg_free"):
                df = lik.deg_free.item()
                if df > 2:
                    var_t = var_t * (df / (df - 2))
            
            means_gpu[i:end_idx] = mean_t
            vars_gpu[i:end_idx] = var_t
    
    return rf_pred_grid + means_gpu.cpu().numpy(), vars_gpu.cpu().numpy()


# ---------------------------------------------------------------------------
# Per-isotope training worker with CV diagnostics
# ---------------------------------------------------------------------------
def _train_one_isotope(iso, samples_df, mean, use_environmental_vars,
                       n_iters, lr, verbose, env_columns,
                       noise_init=None, per_type_params=None,
                       test_for_fit=False, cv_folds=5):        # ← new params
    try:
        # ── Resolve per-type hyperparams ──────────────────────────────────────
        iso_params = {}
        if per_type_params:
            for ftype, flist in FEATURES_DICT.items():
                members = flist if isinstance(flist, list) else [flist]
                if iso in members and ftype in per_type_params:
                    iso_params = per_type_params[ftype]
                    break

        iso_lr         = iso_params.get("lr",              lr)
        iso_n_iters    = iso_params.get("n_iters",         n_iters)
        iso_noise_init = iso_params.get("noise_init",      noise_init)
        iso_matern_nu  = iso_params.get("matern_nu",       1.5)
        iso_rf_n_est   = iso_params.get("rf_n_estimators", 400)
        iso_rf_minleaf = iso_params.get("rf_min_samples",  9)
        iso_rf_maxfeat = iso_params.get("rf_max_features", "log2")

        df_iso = samples_df[~samples_df[iso].isna()].copy()
        if df_iso.shape[0] < 3:
            if verbose:
                print(f"[{iso}] Only {df_iso.shape[0]} non-NaN samples -> skipping.")
            return iso, None

        X_coords  = np.vstack([df_iso["Latitude"].values,
                                df_iso["Longitude"].values]).T
        y         = df_iso[iso].values.astype(np.float32)
        rf_model  = None
        residuals = y.copy()
        available_env = []

        if isinstance(env_columns, dict):
            iso_env_cols = env_columns.get(iso, [])
        else:
            iso_env_cols = env_columns if env_columns else []

        # ── Step 1: RF on env vars ────────────────────────────────────────────
        X_env_np = None   # kept for CV residuals below
        if use_environmental_vars and len(iso_env_cols) > 0:
            available_env = [c for c in iso_env_cols if c in df_iso.columns]

            if len(available_env) == 0:
                if verbose:
                    print(f"[{iso}] No valid env cols found, falling back to GP-only.")
            else:
                U         = df_iso[available_env].values.astype(np.float32)
                X_env_np  = U                              # ← saved for CV
                valid_env = ~np.isnan(U).any(axis=1)

                if valid_env.sum() >= 3:
                    rf_model = train_rf(
                        U[valid_env], y[valid_env],
                        n_estimators=iso_rf_n_est,
                        min_samples_leaf=iso_rf_minleaf,
                        max_features=iso_rf_maxfeat,
                    )

                    os.makedirs("models/RF_GPR", exist_ok=True)
                    torch.save(
                        {"rf_model": rf_model, "features": available_env},
                        f"models/RF_GPR/{iso}_rf_model.pt"
                    )

                    rf_train_pred            = np.zeros_like(y)
                    rf_train_pred[valid_env] = rf_model.predict(
                        U[valid_env]
                    ).astype(np.float32)
                    residuals = y - rf_train_pred

                    if verbose:
                        r2 = 1 - np.var(residuals[valid_env]) / np.var(y[valid_env])
                        print(f"[{iso}] RF R²={r2:.3f} | env cols: {available_env}")
                else:
                    if verbose:
                        print(f"[{iso}] Not enough valid env rows for RF, "
                              f"falling back to GP-only.")

        # ── [test_for_fit] Cross-validated residuals ──────────────────────────
        # Computed BEFORE the final model so VRAM is free for fold models first.
        cv_residuals = None
        if test_for_fit:
            if verbose:
                print(f"[{iso}] Running {cv_folds}-fold CV for honest residuals …")
            cv_residuals = _compute_cv_residuals(
                X_coords, y, X_env_np,
                mean=mean,
                n_iters=iso_n_iters, lr=iso_lr,
                noise_init=iso_noise_init, matern_nu=iso_matern_nu,
                verbose=verbose, n_folds=cv_folds,
            )

        # ── Step 2: GP on residuals (full model) ─────────────────────────────
        resid_for_diag = residuals[~np.isnan(residuals)].astype(np.float64)

        X_coords_t  = torch.from_numpy(X_coords.astype(np.float32)).pin_memory().to(device, non_blocking=True)
        residuals_t = torch.from_numpy(residuals.astype(np.float32)).pin_memory().to(device, non_blocking=True)

        model, lik, loss_hist = train_single_gp(
            X_coords_t, residuals_t,
            mean=mean,
            n_iters=iso_n_iters,
            lr=iso_lr,
            noise_init=iso_noise_init,
            matern_nu=iso_matern_nu,
            verbose=verbose,
        )

        # ── Residual diagnostics ──────────────────────────────────────────────
        p_normal   = 1.0
        p_studentt = 1.0
        gp_noise_var = 0.0

        if model is not None and lik is not None:
            if test_for_fit and cv_residuals is not None:
                # Out-of-sample path: prefer CV residuals
                valid_mask     = ~np.isnan(cv_residuals)
                resid_for_diag = cv_residuals[valid_mask].astype(np.float64)
                if verbose:
                    print(f"[{iso}] Using {valid_mask.sum()} CV residuals for diagnostics "
                          f"({(~valid_mask).sum()} NaN folds excluded).")
            # else resid_for_diag already set to in-sample residuals above

            if len(resid_for_diag) >= 8:
                _, p_normal   = normaltest(resid_for_diag)
                df_val        = lik.deg_free.item() if hasattr(lik, 'deg_free') else 4.0
                df_fit, loc_fit, scale_fit = scipy_t.fit(resid_for_diag, f0=df_val)
                resid_std     = (resid_for_diag - loc_fit) / scale_fit
                _, p_studentt = kstest(resid_std, lambda x: scipy_t.cdf(x, df=df_val))

            if hasattr(lik, 'noise'):
                gp_noise_var = float(lik.noise.item())

        if device.type == "cuda":
            torch.cuda.empty_cache()

        return iso, {
            'model':        model,
            'lik':          lik,
            'rf_model':     rf_model,
            'Xcoords':      X_coords,
            'loss_history': loss_hist,
            'env_cols':     available_env,
            'residuals':    resid_for_diag,      # CV residuals when test_for_fit=True
            'cv_residuals': cv_residuals,         # raw array, None if test_for_fit=False
            'test_for_fit': test_for_fit,         # bookkeeping flag for plots
            'residual_var': float(np.var(resid_for_diag)) if len(resid_for_diag) > 0 else 0.0,
            'gp_noise_var': gp_noise_var,
            'p_normal':     p_normal,             # ← new
            'p_studentt':   p_studentt,           # ← new
        }

    except NotPSDError:
        print(f"[WARNING] [{iso}] Covariance not PSD. Skipping.")
        if device.type == "cuda": torch.cuda.empty_cache()
        return iso, None
    except RuntimeError as e:
        print(f"[WARNING] [{iso}] Torch runtime error: {e}. Skipping.")
        if device.type == "cuda": torch.cuda.empty_cache()
        return iso, None
    except Exception as e:
        print(f"[WARNING] [{iso}] Unexpected error: {e}. Skipping.")
        if device.type == "cuda": torch.cuda.empty_cache()
        return iso, None

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------@timer
def train_per_isotope_gps_parallel(samples_df, isotopes, outfile, mean, env_columns,
                                   use_environmental_vars=False,
                                   n_iters=400, lr=0.05, verbose=False,
                                   n_jobs=-1,
                                   noise_init=None,
                                   per_type_params=None,
                                   test_for_fit=False,    # ← new
                                   cv_folds=5):           # ← new
    valid_isotopes = [
        iso for iso in isotopes
        if samples_df[~samples_df[iso].isna()].shape[0] >= 3
    ]
    if len(valid_isotopes) == 0:
        return {}

    if test_for_fit:
        print(f"\n[test_for_fit=True] Will run {cv_folds}-fold CV per isotope for "
              f"honest residual diagnostics.\n"
              f"  Fold models use n_iters // 2 = {max(50, n_iters // 2)} iterations.\n"
              f"  Wall time will be roughly {cv_folds * 0.5 + 1:.1f}× longer.\n")

    results = {}
    for iso in tqdm(valid_isotopes, desc="Training GPs", unit="isotope"):
        iso_key, entry = _train_one_isotope(
            iso, samples_df, mean, use_environmental_vars,
            n_iters, lr, verbose, env_columns,
            noise_init=noise_init,
            per_type_params=per_type_params,
            test_for_fit=test_for_fit,    # ← forwarded
            cv_folds=cv_folds,            # ← forwarded
        )
        results[iso_key] = entry

        if verbose and device.type == "cuda":
            used  = torch.cuda.memory_allocated() / 1e6
            total = torch.cuda.get_device_properties(0).total_memory / 1e6
            print(f"  [{iso}] VRAM used: {used:.0f} / {total:.0f} MB")

    return results

# ---------------------------------------------------------------------------
# Likelihood maps (Student-t)
# ---------------------------------------------------------------------------
def compute_likelihood_maps_for_sample(means, vars_, y_obs, trained_gps=None, iso_list=None):
    n_grid, m = means.shape
    liks = np.ones((n_grid, m), dtype=np.float64)
    for j in range(m):
        if np.isnan(y_obs[j]):
            continue
        entry = trained_gps[iso_list[j]] if trained_gps else {}
        df = entry['lik'].deg_free.item() if entry.get('lik') else 4.0
        liks[:, j] = t.pdf(y_obs[j], df=df, loc=means[:, j], scale=np.sqrt(np.maximum(vars_[:, j], 1e-10)))
    return liks


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__name__} took {time.time() - start:.2f}s")
        return result
    return wrapper


def add_coast_and_borders(ax):
    ax.add_feature(cfeature.OCEAN, zorder=0, facecolor='lightblue')
    ax.add_feature(cfeature.LAND, zorder=0, facecolor='lightgray')
    ax.add_feature(cfeature.COASTLINE.with_scale('10m'), linewidth=0.6)
    ax.add_feature(cfeature.BORDERS.with_scale('10m'), linewidth=0.6)


def save_tricontour_on_land(A_coords, values, land_mask, extent, outpath, cmap='viridis', levels=50, title=None):
    land_coords = A_coords[land_mask]
    land_vals = values[land_mask]
    if len(land_coords) == 0 or np.all(np.isnan(land_vals)):
        fig = plt.figure(figsize=(10, 8))
        ax = plt.axes(projection=ccrs.PlateCarree())
        add_coast_and_borders(ax)
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        plt.savefig(outpath, bbox_inches='tight', dpi=300)
        plt.close()
        return
    triang = mtri.Triangulation(land_coords[:, 1], land_coords[:, 0])
    fig = plt.figure(figsize=(10, 8))
    ax = plt.axes(projection=ccrs.PlateCarree())
    add_coast_and_borders(ax)
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    tcf = ax.tricontourf(triang, land_vals, levels=levels, cmap=cmap, transform=ccrs.PlateCarree())
    plt.colorbar(tcf, ax=ax, label='Value')
    if title:
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(outpath, bbox_inches='tight', dpi=300)
    plt.close()


def hpd_mask_from_posterior(posterior, levels=[0.5, 0.9, 0.95]):
    idx_sorted = np.argsort(-posterior)
    cum = np.cumsum(posterior[idx_sorted])
    masks = {}
    for lvl in levels:
        cutoff = np.searchsorted(cum, lvl, side='right')
        mask = np.zeros_like(posterior, dtype=bool)
        if cutoff > 0:
            mask[idx_sorted[:cutoff]] = True
        masks[lvl] = mask
    return masks


def _extract_features():
    flat = []
    for ft in FEATURE_TYPES:
        items = FEATURES_DICT[ft]
        flat.extend(items) if isinstance(items, list) else flat.append(items)
    return flat

def train_rf(X_env, y, n_estimators=400, min_samples_leaf=9,
             max_features='log2', random_state=42):
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=-1
    )
    rf.fit(X_env, y)
    return rf

# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
@timer
def run_RF_gpr_pipeline(samples_df, isotopes, env_df, env_columns, test_samples_df, outfile,
                        use_environmental_vars=USE_ENV_VAR, grid_resolution=GRID_RESOLUTION,
                        n_iters=GPR_N_ITERS, lr=GPR_LR, plot_isoscapes_flag=PLOT_ISOSCAPES,
                        bbox=BBOX, prior_type=PRIOR_TYPE, verbose=VERBOSE, mean=None,
                        plot_hpd=PLOT_HPD, test_for_fit=True, cv_folds=5, completeness_required=None, **kwargs):
    mean = None
    test_samples_names = [test_samples_df["matchname"].ravel()]

    # Build grid
    lat_lin = np.linspace(bbox[0], bbox[1], grid_resolution)
    lon_lin = np.linspace(bbox[2], bbox[3], grid_resolution)
    Lon_grid, Lat_grid = np.meshgrid(lon_lin, lat_lin)
    A_coords = np.column_stack([Lat_grid.ravel(), Lon_grid.ravel()])
    extent = [bbox[2], bbox[3], bbox[0], bbox[1]]
    
    # Environment grid
    if isinstance(env_columns, dict):
        env_columns_flat = list(dict.fromkeys(col for cols in env_columns.values() for col in cols))
    else:
        env_columns_flat = list(env_columns) if env_columns else []
    
    U_grid = env_df[env_columns_flat].values.astype(np.float32) if use_environmental_vars and env_columns_flat else None
    
    # Land mask
    land_mask = build_land_mask_natural_earth(A_coords, resolution='10m', bbox=bbox)
    
    # Train
    trained_gps = train_per_isotope_gps_parallel(
        samples_df, isotopes, outfile, mean, env_columns,
        use_environmental_vars=use_environmental_vars,
        n_iters=n_iters, lr=lr, verbose=verbose,
        test_for_fit=test_for_fit, cv_folds=cv_folds
    )
    
    # Feature correlation filter (using CV residuals when available)
    if DROP_CORRELATION:
        isotopes = drop_correlated_features(
            trained_gps, isotopes, samples_df,
            threshold=CORRELATION_THRESHOLD, verbose=verbose
        )
        trained_gps = {iso: trained_gps[iso] for iso in isotopes if iso in trained_gps}
    
    # Print diagnostics
    if verbose:
        residuals_dict = {}
        for iso in isotopes:
            entry = trained_gps.get(iso)
            if entry is None or entry.get('model') is None:
                continue
            resid = entry.get('residuals', np.array([]))
            residuals_dict[iso] = resid

            # ── Print normality + Student-t KS summary per isotope ──────────
            if len(resid) >= 3:
                p_norm = entry.get('p_normal',   1.0)
                p_t    = entry.get('p_studentt', 1.0)
                flag_norm = " [NON-NORMAL]" if p_norm < 0.05 else ""
                flag_t    = " [WEAK T-FIT]" if p_t   < 0.05 else ""
                src_label = "(CV out-of-sample)" if entry.get('test_for_fit') else "(in-sample train)"
                print(f"  [{iso}] {src_label} "
                      f"normaltest p={p_norm:.4f}{flag_norm} "
                      f"| Student-t KS p={p_t:.4f}{flag_t}")

        # ── Cross-isotope residual correlation ───────────────────────────────
        if len(residuals_dict) > 1:
            print("\n=== Cross-isotope residual correlation matrix ===")
            min_len = min(len(v) for v in residuals_dict.values())
            res_df  = pd.DataFrame({iso: v[:min_len] for iso, v in residuals_dict.items()})
            with open('residual_correlation_matrix.txt', 'w') as f:
                f.write("Cross-isotope residual correlation matrix\n")
                f.write("=" * 50 + "\n")
                f.write(str(res_df.corr()))
                f.write("\n\nStrong correlations (|r| > 0.3):\n")
                for (iso1, iso2), r in res_df.corr().unstack().items():
                    if iso1 < iso2 and abs(r) > 0.3:
                        f.write(f"  {iso1} <-> {iso2}: r = {r:.3f}\n")

            plt.figure(figsize=(8, 6))
            plt.imshow(res_df.corr(), cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
            plt.colorbar(label='Correlation')
            plt.xticks(range(len(res_df.columns)), res_df.columns, rotation=45)
            plt.yticks(range(len(res_df.columns)), res_df.columns)
            plt.title('Cross-isotope residual correlation heatmap')
            plt.tight_layout()
            plt.savefig('residual_correlation_heatmap.png', dpi=150)
            plt.close()

        # ── Per-isotope residual diagnostic plots ────────────────────────────
        os.makedirs("figures/normal_distr/rf_gpr", exist_ok=True)
        for iso in isotopes:
            from scipy import stats
            entry = trained_gps.get(iso)
            if entry is None:
                continue
            res = entry.get('residuals', np.array([]))
            if len(res) == 0:
                continue

            df_val    = entry['lik'].deg_free.item() if entry.get('lik') else 4.0
            p_normal  = entry.get('p_normal', 1.0)
            src_label = "CV out-of-sample" if entry.get('test_for_fit') else "in-sample (train)"

            fig, axes = plt.subplots(1, 2, figsize=(10, 4))

            # Histogram
            axes[0].hist(res, bins=20, edgecolor='k', alpha=0.7)
            axes[0].grid(True)
            axes[0].set_title(f'{iso} residuals [{src_label}]', fontsize=14)

            # Enhanced Q-Q with 95 % CI band
            n         = len(res)
            quantiles = np.arange(1, n + 1) / (n + 1)

            if p_normal >= NORMALITY_ALPHA:
                dist      = stats.norm
                sparams   = ()
                title_str = f'{iso} Q-Q (Gaussian)'
            else:
                dist      = stats.t
                sparams   = (df_val,)
                title_str = f'{iso} Q-Q (Student-t, df={df_val:.2f})'

            theoretical_q = dist.ppf(quantiles, *sparams)
            sample_q      = np.sort(res)
            q25, q75      = np.percentile(sample_q, [25, 75])
            t25, t75      = dist.ppf([0.25, 0.75], *sparams)
            slope         = (q75 - q25) / (t75 - t25)
            intercept     = q25 - slope * t25
            fit_line      = slope * theoretical_q + intercept
            se            = (slope / stats.norm.pdf(theoretical_q)) * np.sqrt(
                                quantiles * (1 - quantiles) / n)
            upper = fit_line + 1.96 * se
            lower = fit_line - 1.96 * se

            axes[1].plot(theoretical_q, sample_q,  'o', ms=5, color='steelblue', alpha=0.6)
            axes[1].plot(theoretical_q, fit_line,  'k-', linewidth=1, label='Reference line')
            axes[1].fill_between(theoretical_q, lower, upper,
                                 alpha=0.2, color='red', label='95% CI')
            axes[1].set_xlabel('Theoretical quantiles', fontsize=12)
            axes[1].set_ylabel('Sample quantiles',      fontsize=12)
            axes[1].set_title(title_str, fontsize=14)
            axes[1].legend(fontsize=11)
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(f'output/RF_GPR/residuals//{iso}_residual_diagnostics.png', dpi=150)
            plt.close()

        print("\n=== Learned df per isotope ===")
        for iso, entry in trained_gps.items():
            if entry and entry.get('lik'):
                print(f"  {iso}: df = {entry['lik'].deg_free.item():.3f}")
        # Save test scores (p-values, residual variance, noise variance) to CSV
        test_scores = []
        for iso in isotopes:
            entry = trained_gps.get(iso)
            if entry is None:
                continue
            test_scores.append({
                'isotope': iso,
                'p_normal': entry.get('p_normal', np.nan),
                'p_studentt': entry.get('p_studentt', np.nan),
                'residual_var': entry.get('residual_var', np.nan),
                'gp_noise_var': entry.get('gp_noise_var', np.nan),
                'test_for_fit': entry.get('test_for_fit', False),
                'n_residuals': len(entry.get('residuals', []))
            })

        test_scores_df = pd.DataFrame(test_scores)
        test_scores_df.to_csv('output/RF_GPR/residuals/feature_test_scores.csv', index=False)
        print(f"\nSaved test scores for {len(test_scores)} features to output/RF_GPR/residuals/feature_test_scores.csv")

        print("\n=== Learned df per isotope ===")
        for iso, entry in trained_gps.items():
            if entry and entry.get('lik'):
                print(f"{iso}: df = {entry['lik'].deg_free.item():.3f}")
    
    # Predict on grid
    means, vars_, iso_list = predict_all_isotopes_on_grid(
        trained_gps, A_coords, U_grid, env_columns, env_columns_flat
    )
    
    # Test samples
    prior = np.where(land_mask, 1.0, 0.0)
    prior /= prior.sum()
    results = {}
    
    for idx, row in test_samples_df.iterrows():
        sample_name = f"sample_{idx}"
        y_obs = np.array([row.get(iso, np.nan) for iso in iso_list], dtype=np.float64)
        test_lat, test_lon = row['Latitude'], row['Longitude']
        
        lik_maps = compute_likelihood_maps_for_sample(means, vars_, y_obs, trained_gps, iso_list)
        iso_outputs = {}
        
        
        for j, iso in enumerate(iso_list):
            lik_land      = np.where(land_mask, np.exp(lik_maps[:, j]), 0.0)
            s             = lik_land.sum()
            #lik_land_norm = lik_land / s if s > 0 else lik_land
            #out_landnorm  = (f"{outfile}/individual_maps/"
             #                f"{sample_name}_{iso}_lik_landnorm.png")
            if plot_isoscapes_flag:
                """
                save_tricontour_on_land(
                    A_coords, lik_land_norm, land_mask, extent, out_landnorm,
                    cmap='magma',
                    title=f"{sample_name} - {iso} likelihood (norm over land)"
                )
                iso_outputs[iso] = {'lik_land_norm': lik_land_norm,
                                    'plot_landnorm': out_landnorm}"""
                
                mean_map = means[:, j]
                var_map  = vars_[:, j]

                lik_land = np.where(land_mask, np.exp(lik_maps[:, j]), 0.0)

                # Normalize for stability (important!)
                lik_land = lik_land / (lik_land.sum() + 1e-12)

                out_3panel = f"{outfile}/combined_maps/{sample_name}_{iso}_3panel.png"
                os.makedirs(f"{outfile}/combined_maps", exist_ok=True)

                save_3panel_map(
                    A_coords,
                    land_mask,
                    extent,
                    mean_map,
                    var_map,
                    lik_land,
                    out_3panel,
                    title_prefix=f"Sample {str(test_samples_names[idx])} - {iso}", true_coord=(test_lat, test_lon)                )

    
        

        # Posterior (log-space)
        log_lik = np.sum(np.log(np.maximum(lik_maps, 1e-300)), axis=1)
        log_lik[~land_mask] = -np.inf
        log_lik -= np.nanmax(log_lik)
        posterior = np.exp(log_lik) * prior
        posterior = posterior / posterior.sum() if posterior.sum() > 0 else np.where(land_mask, 1.0 / land_mask.sum(), 0.0)
        
        mode_idx = np.nanargmax(posterior)
        mode_coord = A_coords[mode_idx]
        distance = haversine((mode_coord[0], mode_coord[1]), (test_lat, test_lon), unit='km')
        
        results[sample_name] = {'distance_km': distance}
    
    return results


def predict_all_isotopes_on_grid(trained_gps, A_coords, U_grid, env_columns, env_columns_flat):
    iso_list = list(trained_gps.keys())
    means = np.zeros((A_coords.shape[0], len(iso_list)), dtype=np.float32)
    vars_ = np.zeros_like(means)
    
    for j, iso in enumerate(tqdm(iso_list, desc="Predicting on grid")):
        entry = trained_gps[iso]
        U_iso = None
        if U_grid is not None and env_columns:
            iso_cols = env_columns.get(iso, []) if isinstance(env_columns, dict) else env_columns
            if iso_cols:
                col_to_idx = {col: i for i, col in enumerate(env_columns_flat)}
                idxs = [col_to_idx[c] for c in iso_cols if c in col_to_idx]
                if idxs:
                    U_iso = U_grid[:, idxs]
        
        mu, var = predict_gp_on_grid((entry['model'], entry['lik']), entry.get('rf_model'), A_coords, U_iso)
        means[:, j] = mu
        vars_[:, j] = var
    return means, vars_, iso_list


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-for-fit", action="store_true", default=True)
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()
    
    isotopes = _extract_features()
    samples = pd.read_csv(DATA_PATH)
    samples.columns = samples.columns.str.strip()
    samples = samples.replace("NA", np.nan)
    
    env_df = pd.read_csv(GRID_PATH)
    env_df.columns = env_df.columns.str.strip()
    
    # Train/test split
    test_idx = np.random.choice(len(samples), 5, replace=False)
    test_samples_df = samples.iloc[test_idx].reset_index(drop=True)
    samples = samples.drop(test_idx).reset_index(drop=True)
    
    # Scale features
    if USE_ENV_VAR:
        for col in ENV_VARS:
            scaler = StandardScaler()
            env_df[col] = scaler.fit_transform(env_df[[col]])
            if col in samples.columns:
                samples[col] = scaler.transform(samples[[col]])
    
    for iso in isotopes:
        scaler = StandardScaler()
        samples[iso] = scaler.fit_transform(samples[[iso]])
        test_samples_df[iso] = scaler.transform(test_samples_df[[iso]])
    
    results = run_RF_gpr_pipeline(
        samples, isotopes, env_df, ENV_VARS, test_samples_df,
        outfile="output/GPR", test_for_fit=args.test_for_fit, cv_folds=args.cv_folds
    )
    
    for k, v in results.items():
        print(f"{k} | MAP distance: {v['distance_km']:.1f} km")