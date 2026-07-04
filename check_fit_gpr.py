# provenance_gptorch_optionA_group_tests_gpu.py
# GPU-optimized for NVIDIA Quadro T1000 Max-Q (4 GB GDDR6, Turing, 896 CUDA cores)
#
# Changes vs original:
#   [1] Global: cudnn.benchmark=True, TF32 matmul, AMP GradScaler ready
#   [2] train_single_gp: AMP autocast (FP16 Tensor Cores), GradScaler
#   [3] _train_one_isotope: pinned-memory tensors, keep on GPU, cuda.empty_cache()
#   [4] train_per_isotope_gps_parallel: sequential GPU loop (threading hurt 1-GPU setups)
#   [5] predict_gp_on_grid: batch_size 16 000, pre-allocate GPU output tensors
#   [6] predict_all_isotopes_on_grid: sequential (same reason as [4])
#   [7] test_for_fit flag: cross-validated (K-fold) residuals for honest fit diagnostics
#       When test_for_fit=True, normality tests, Student-t KS tests, residual_var,
#       and the correlation filter all use out-of-sample residuals from K-fold CV
#       rather than in-sample training residuals.  The final deployed model is still
#       trained on all data — only the diagnostic statistics change.

import os
import traceback
import numpy as np
import pandas as pd
import torch
import gpytorch
from scipy.stats import norm, normaltest, gaussian_kde
from sklearn.neighbors import KDTree
from sklearn.model_selection import KFold
import pyproj
from scipy.stats import anderson
from joblib import Parallel, delayed
from sklearn.preprocessing import MinMaxScaler
from linear_operator.utils.errors import NotPSDError
import time
from functools import wraps
from scipy.stats import shapiro
import pickle
import geopandas as gpd
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io import shapereader
from shapely.geometry import Point, shape
from shapely.prepared import prep
import math
from haversine import haversine, Unit
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import kstest, t
from scipy.stats import probplot
from scipy.stats import kstest, t


from Timbertracing_Thesis.config import (
    LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, GRID_RESOLUTION, DATA_PATH,
    ENV_VARS, FEATURES_DICT, FEATURE_TYPES, TEST_METHOD, OUTPUT_FILE,
    GPR_N_ITERS, GPR_LR, PLOT_ISOSCAPES, PRIOR_TYPE, USE_ENV_VAR, VERBOSE, COMPLETENESS_REQUIRED,
    GPR_MEAN, GEO_DICT, CARDINAL_SITE_CLUSTERS, PLOT_HPD, MAIN_METHOD, VARIOGRAM_MODEL,
    PCA_ENABLED, DROP_CORRELATION, CORRELATION_THRESHOLD, N_COMPONENTS, KRIGING_METHOD,
    get_site_name, GPR_NOISE_INIT, GRID_PATH, KDE_DISTR
)
import matplotlib.tri as mtri
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from sklearn.preprocessing import StandardScaler
import warnings
from tqdm import tqdm

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning)


import pandas as pd
from Timbertracing_Thesis.config import FEATURES_DICT, FEATURE_TYPES

isotopes = []
for ft in FEATURE_TYPES:
    items = FEATURES_DICT[ft]
    if isinstance(items, list):
        isotopes.extend(items)
    else:
        isotopes.append(items)

for iso in isotopes:
    if not isinstance(iso, str):
        print(f"Bad entry: {repr(iso)}, type={type(iso)}")

# ── [1] GPU global setup ────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if device.type == "cuda":
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[GPU] Using {torch.cuda.get_device_name(0)}")
    print(f"[GPU] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("[GPU] CUDA not available — running on CPU")

os.makedirs("output/gpr", exist_ok=True)

from data_prep.build_land_mask import build_land_mask_natural_earth

BBOX = (LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)
from gpr_speedup_gpu import apply_speedups, compute_posterior
import sys as _sys
apply_speedups(_sys.modules[__name__])

NORMALITY_ALPHA = 0.05
hoi = True

# Prediction batch size tuned for 4 GB VRAM.
_PREDICT_BATCH_SIZE = 16_000


# ---------------------------------------------------------------------------
# Per-feature atmospheric kernel (unchanged)
# ---------------------------------------------------------------------------
class PerFeatureLinearKernel(gpytorch.kernels.Kernel):
    has_lengthscale = False

    def __init__(self, num_dimensions, active_dims=None):
        super().__init__(active_dims=active_dims)
        self.num_dimensions = num_dimensions
        self.register_parameter(
            name="raw_weights",
            parameter=torch.nn.Parameter(torch.zeros(num_dimensions))
        )
        self.register_constraint("raw_weights", gpytorch.constraints.Positive())

    @property
    def weights(self):
        return self.raw_weights_constraint.transform(self.raw_weights)

    def forward(self, x1, x2, diag=False, **params):
        if x1.shape[-1] != self.num_dimensions:
            print(f"WARNING: Expected {self.num_dimensions} dimensions but got {x1.shape[-1]}")
        w2 = self.weights ** 2
        if diag:
            return torch.sum(w2 * x1 * x2, dim=-1)
        return (x1 * w2).matmul(x2.transpose(-1, -2))


# ---------------------------------------------------------------------------
# Correlation filter
# ---------------------------------------------------------------------------
def drop_correlated_features(trained_gps, isotopes, samples_df,
                              threshold=DROP_CORRELATION, verbose=False):
    """
    Uses 'cv_residuals' when available (test_for_fit=True path) so that the
    correlation filter operates on honest out-of-sample residuals rather than
    in-sample residuals that a GP can partially interpolate away.
    Falls back to 'residuals' for backwards compatibility.
    """
    residuals_dict = {}
    n_obs = {}
    signal_ratios = {}

    for iso in isotopes:
        entry = trained_gps.get(iso)
        if entry is None or entry.get('model') is None:
            continue
        df_iso = samples_df[~samples_df[iso].isna()].copy()
        X_coords = np.vstack([df_iso["Latitude"].values,
                               df_iso["Longitude"].values]).T
        y_true = df_iso[iso].values.astype(np.float32)

        # Prefer cross-validated residuals when they exist
        cv_resid = entry.get('cv_residuals', None)
        if cv_resid is not None and len(cv_resid) == len(y_true):
            resid = cv_resid
        else:
            mu_train, _ = predict_gp_on_grid(
                (entry['model'], entry['lik']), X_coords, entry.get('U')
            )
            resid = y_true - mu_train

        residuals_dict[iso] = pd.Series(resid, index=df_iso.index)
        n_obs[iso] = len(y_true)
        signal_ratios[iso] = spatial_signal_ratio(entry['model'], entry['lik'])

    if len(residuals_dict) < 2:
        return isotopes

    res_df = pd.DataFrame(residuals_dict)
    res_df = res_df.dropna()
    corr   = res_df.corr().abs()

    to_drop = set()
    pairs   = [
        (corr.loc[i, j], i, j)
        for idx_i, i in enumerate(corr.columns)
        for j in corr.columns[idx_i + 1:]
    ]
    pairs.sort(reverse=True)

    for r, iso1, iso2 in pairs:
        if r <= threshold:
            break
        if iso1 in to_drop or iso2 in to_drop:
            continue
        sr1 = signal_ratios.get(iso1, 0.0)
        sr2 = signal_ratios.get(iso2, 0.0)
        if sr1 >= sr2:
            to_drop.add(iso2)
            if verbose:
                print(f"  Dropping {iso2} (r={r:.3f} with {iso1}, "
                      f"signal_ratio: {iso1}={sr1:.3f} > {iso2}={sr2:.3f})")
        else:
            to_drop.add(iso1)
            if verbose:
                print(f"  Dropping {iso1} (r={r:.3f} with {iso2}, "
                      f"signal_ratio: {iso2}={sr2:.3f} > {iso1}={sr1:.3f})")

    kept = [iso for iso in isotopes if iso not in to_drop]
    print(f"\n=== Feature correlation filter (threshold |r| > {threshold}) ===")
    print(f"  Removed {len(to_drop)} features: {sorted(to_drop)}")
    print(f"  Keeping {len(kept)} features")

    with open("models/GPR/kept_features.pkl", "wb") as f:
        pickle.dump(kept, f)
    return kept


def spatial_signal_ratio(model, lik):
    covar = model.covar_module
    if hasattr(covar, 'kernels'):
        scale_kernel = next(
            (k for k in covar.kernels if isinstance(k, gpytorch.kernels.ScaleKernel)),
            None
        )
        if scale_kernel is None:
            return 0.0
        spatial_var = scale_kernel.outputscale.item()
    elif isinstance(covar, gpytorch.kernels.ScaleKernel):
        spatial_var = covar.outputscale.item()
    else:
        return 0.0
    noise_var = lik.noise.item()
    return spatial_var / (spatial_var + noise_var)


# ---------------------------------------------------------------------------
# GP model (unchanged)
# ---------------------------------------------------------------------------
class SingleIsoGPModel(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points, n_coords=2, p_atm=0, mean='constant'):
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

        input_dim = inducing_points.shape[1]
        if mean == "constant":
            self.mean_module = gpytorch.means.ConstantMean()
        else:
            self.mean_module = gpytorch.means.LinearMean(input_size=input_dim)

        matern = gpytorch.kernels.MaternKernel(nu=1.5, ard_num_dims=2, active_dims=[0, 1])
        matern = gpytorch.kernels.ScaleKernel(matern)

        if p_atm > 0:
            atm_active = list(range(n_coords, n_coords + p_atm))
            atm_kernel = PerFeatureLinearKernel(num_dimensions=p_atm, active_dims=atm_active)
            self.covar_module = matern + atm_kernel
        else:
            self.covar_module = matern

    def forward(self, x):
        mean_x  = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


def plot_all_gp_losses(trained_gps, outpath="output/gpr/gp_loss_all_isotopes.png"):
    pass


# ---------------------------------------------------------------------------
# [2] GPU-optimized GP training
# ---------------------------------------------------------------------------
def train_single_gp(train_x, train_y, mean, env_columns, n_iters=300, lr=0.05,
                    n_coords=2, p_atm=None, verbose=False, noise_init=1e-3):

    if train_x.shape[0] < 3:
        return None, None, []

    actual_input_dim = train_x.shape[1]
    if p_atm is None:
        p_atm = actual_input_dim - n_coords

    likelihood = gpytorch.likelihoods.StudentTLikelihood(
        deg_free_constraint=gpytorch.constraints.Interval(2.1, 30.0)
    ).to(device)

    with torch.no_grad():
        likelihood.deg_free.fill_(4.0)

    n_inducing      = min(500, train_x.shape[0])
    inducing_points = train_x[:n_inducing].clone()

    model = SingleIsoGPModel(
        inducing_points,
        n_coords=n_coords,
        p_atm=p_atm,
        mean=mean
    ).to(device)

    model.train()
    likelihood.train()

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(likelihood.parameters()),
        lr=lr
    )

    mll = gpytorch.mlls.VariationalELBO(
        likelihood, model, num_data=train_y.size(0)
    )

    use_amp = (device.type == "cuda" and n_iters > 50)
    scaler  = torch.cuda.amp.GradScaler(enabled=use_amp)

    loss_history = []

    with gpytorch.settings.cholesky_jitter(1e-3):
        for i in range(n_iters):
            optimizer.zero_grad(set_to_none=True)
            output = model(train_x)
            loss   = -mll(output, train_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(likelihood.parameters()),
                max_norm=1.0
            )
            optimizer.step()
            loss_history.append(loss.item())

            if verbose and i % 50 == 0:
                print(f"  Iter {i} | Loss: {loss.item():.3f} | "
                    f"df: {likelihood.deg_free.item():.3f}")

    model.eval()
    likelihood.eval()
    return model, likelihood, loss_history


# ---------------------------------------------------------------------------
# [7] Cross-validated residual computation
#
# Trains K temporary fold models on (N - N/K) points, predicts the held-out
# fold, then discards the fold model.  The final model (trained on all data)
# is unchanged; only the diagnostic residuals are collected from folds.
#
# Design decisions:
#   - n_folds=5 by default (good bias-variance trade-off; each fold still has
#     80 % of the data, so the fold GP is close to the full GP).
#   - Fold models use the same n_iters / lr as the full model so hyperparameter
#     estimates are comparable.
#   - We reduce n_iters by half for fold models (n_iters // 2) to keep wall
#     time reasonable; the goal is honest residuals, not perfect fold models.
#   - VRAM is cleared after every fold model.
#   - If any fold fails (too few points, Cholesky error), we fall back to NaN
#     for those held-out points rather than crashing.
# ---------------------------------------------------------------------------
def _compute_cv_residuals(X_full_np, y_np, mean, iso_env_cols, n_coords, p_atm,
                           n_iters, lr, verbose, noise_init, n_folds=5):
    """
    Returns a float32 array of length N containing out-of-sample residuals
    (y_true - y_pred) for every training point via K-fold cross-validation.

    Parameters
    ----------
    X_full_np : np.ndarray, shape (N, D)   — full input matrix (coords [+ env])
    y_np      : np.ndarray, shape (N,)     — target values
    mean, iso_env_cols, n_coords, p_atm, n_iters, lr, verbose, noise_init
               — passed straight through to train_single_gp
    n_folds   : int — number of CV folds (default 5)

    Returns
    -------
    cv_residuals : np.ndarray, shape (N,), dtype float32
        NaN entries indicate a fold that failed to train or had too few points.
    """
    N = len(y_np)
    cv_residuals = np.full(N, np.nan, dtype=np.float32)

    # Need at least 3 samples per fold train split
    min_train = 3
    if N < min_train + 1:
        if verbose:
            print(f"    [CV] Only {N} samples — cannot do CV, returning NaN residuals.")
        return cv_residuals

    # Reduce actual folds if dataset is tiny
    actual_folds = min(n_folds, N - min_train)
    if actual_folds < 2:
        if verbose:
            print(f"    [CV] Dataset too small for {n_folds}-fold CV — returning NaN residuals.")
        return cv_residuals

    kf = KFold(n_splits=actual_folds, shuffle=True, random_state=42)
    fold_iters = max(50, n_iters // 2)   # half iterations for fold models

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_full_np)):
        if verbose:
            print(f"    [CV] Fold {fold_idx + 1}/{actual_folds} "
                  f"— train {len(train_idx)}, val {len(val_idx)}")

        X_tr = X_full_np[train_idx].astype(np.float32)
        y_tr = y_np[train_idx].astype(np.float32)
        X_val = X_full_np[val_idx].astype(np.float32)
        y_val = y_np[val_idx].astype(np.float32)

        if len(train_idx) < min_train:
            if verbose:
                print(f"    [CV] Fold {fold_idx + 1} train split too small — skipping.")
            continue

        try:
            X_tr_t = (torch.from_numpy(X_tr)
                      .pin_memory()
                      .to(device, non_blocking=True))
            y_tr_t = (torch.from_numpy(y_tr)
                      .pin_memory()
                      .to(device, non_blocking=True))

            if device.type == "cuda":
                torch.cuda.synchronize()

            fold_model, fold_lik, _ = train_single_gp(
                X_tr_t, y_tr_t, mean,
                env_columns=iso_env_cols,
                n_iters=fold_iters, lr=lr,
                n_coords=n_coords,
                p_atm=p_atm,
                verbose=False,          # keep CV fold output quiet
                noise_init=noise_init
            )

            if fold_model is None or fold_lik is None:
                if verbose:
                    print(f"    [CV] Fold {fold_idx + 1} model failed to train — skipping.")
                continue

            # Predict on held-out fold — no env features needed for coords
            # We pass the full X_val (coords [+ env]); predict_gp_on_grid
            # expects A_coords as the coord columns and U as env columns
            # separately, but here X_val already has them merged, so we pass
            # A_coords = X_val[:, :2] and U = X_val[:, 2:] if p_atm > 0.
            val_coords = X_val[:, :n_coords]
            val_U      = X_val[:, n_coords:] if p_atm > 0 else None

            mu_val, _ = predict_gp_on_grid(
                (fold_model, fold_lik), val_coords, val_U
            )

            cv_residuals[val_idx] = (y_val - mu_val.astype(np.float32))

        except (NotPSDError, RuntimeError, Exception) as e:
            if verbose:
                print(f"    [CV] Fold {fold_idx + 1} error: {e} — skipping.")
        finally:
            # Always free fold model VRAM before next fold
            if device.type == "cuda":
                torch.cuda.empty_cache()

    n_valid = np.sum(~np.isnan(cv_residuals))
    if verbose:
        print(f"    [CV] Collected {n_valid}/{N} valid out-of-sample residuals.")
    

    return cv_residuals


# ---------------------------------------------------------------------------
# [5] GPU-optimized grid prediction
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_gp_on_grid(model_lik_tuple, A_coords, U_grid=None,
                       batch_size=_PREDICT_BATCH_SIZE):
    model, lik = model_lik_tuple
    n_grid     = A_coords.shape[0]

    if model is None or lik is None:
        return np.full(n_grid, np.nan), np.full(n_grid, np.nan)

    X_full = A_coords if U_grid is None else np.hstack([A_coords, U_grid])

    means_gpu = torch.zeros(n_grid, device=device, dtype=torch.float32)
    vars_gpu  = torch.zeros(n_grid, device=device, dtype=torch.float32)

    for i in range(0, n_grid, batch_size):
        end_idx = min(i + batch_size, n_grid)
        X_np    = X_full[i:end_idx].astype(np.float32)
        X_batch = torch.from_numpy(X_np).pin_memory().to(device, non_blocking=True)

        with gpytorch.settings.fast_pred_var(), \
             gpytorch.settings.cholesky_jitter(1e-3):
            pred   = lik(model(X_batch))
            mean_t = pred.mean
            var_t  = pred.variance

            if mean_t.ndim == 2:
                mean_t = mean_t.mean(dim=0)
                var_t  = var_t.mean(dim=0)

            if hasattr(lik, "deg_free"):
                df = lik.deg_free.item()
                if df > 2:
                    var_t = var_t * (df / (df - 2))

            means_gpu[i:end_idx] = mean_t
            vars_gpu[i:end_idx]  = var_t

    return means_gpu.cpu().numpy(), vars_gpu.cpu().numpy()


# ---------------------------------------------------------------------------
# Utilities (unchanged)
# ---------------------------------------------------------------------------
def timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start  = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__name__} took {time.time() - start:.2f}s")
        return result
    return wrapper


def add_coast_and_borders(ax):
    ax.add_feature(cfeature.OCEAN,              zorder=0, facecolor='lightblue')
    ax.add_feature(cfeature.LAND,               zorder=0, facecolor='lightgray')
    ax.add_feature(cfeature.COASTLINE.with_scale('10m'), linewidth=0.6)
    ax.add_feature(cfeature.BORDERS.with_scale('10m'),   linewidth=0.6)
    ax.add_feature(cfeature.LAKES.with_scale('10m'),     alpha=0.5)
    ax.add_feature(cfeature.RIVERS.with_scale('10m'),    linewidth=0.3)


def save_tricontour_on_land(A_coords, values, land_mask, extent, outpath,
                             cmap='viridis', levels=50, title=None):
    land_coords = A_coords[land_mask]
    land_vals   = values[land_mask]

    if len(land_coords) == 0 or np.all(np.isnan(land_vals)):
        fig = plt.figure(figsize=(10, 8))
        ax  = plt.axes(projection=ccrs.PlateCarree())
        add_coast_and_borders(ax)
        if extent:
            ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.set_title(title or 'No data')
        plt.tight_layout()
        plt.savefig(outpath, bbox_inches='tight', dpi=300)
        plt.close()
        return

    triang = mtri.Triangulation(land_coords[:, 1], land_coords[:, 0])
    fig    = plt.figure(figsize=(10, 8))
    ax     = plt.axes(projection=ccrs.PlateCarree())
    add_coast_and_borders(ax)
    if extent:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    tcf = ax.tricontourf(triang, land_vals, levels=levels, cmap=cmap,
                         transform=ccrs.PlateCarree())
    plt.colorbar(tcf, ax=ax, label='Value')
    if title:
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(outpath, bbox_inches='tight', dpi=300)
    plt.close()


# ---------------------------------------------------------------------------
# [3] Per-isotope training worker — GPU-optimized
#
# test_for_fit : bool
#   When True, _compute_cv_residuals() is called to produce honest
#   out-of-sample residuals via K-fold CV.  These are stored under the key
#   'cv_residuals' and also replace the values used for 'residuals',
#   'residual_var', 'p_normal', and 'p_studentt'.  The final model is still
#   trained on all data; only the diagnostics change.
#   When False (default), the original behaviour is preserved: residuals are
#   computed on the training data, which can be over-optimistic.
# ---------------------------------------------------------------------------
def _train_one_isotope(iso, samples_df, mean, use_environmental_vars,
                       n_iters, lr, verbose, env_columns, noise_init=1e-3,
                       test_for_fit=False, cv_folds=5):
    """
    Parameters
    ----------
    test_for_fit : bool
        If True, compute diagnostic residuals via K-fold cross-validation
        (out-of-sample) instead of re-predicting on training data.
    cv_folds : int
        Number of CV folds when test_for_fit=True (default 5).
    """
    try:
        df_iso = samples_df[samples_df[iso].notna()].reset_index(drop=True).copy()

        if df_iso.shape[0] < 3:
            if verbose:
                print(f"[{iso}] Only {df_iso.shape[0]} non-NaN samples -> skipping.")
            return iso, None

        X_coords = np.vstack([df_iso["Latitude"].values,
                               df_iso["Longitude"].values]).T
        y        = df_iso[iso].values.astype(np.float32)

        if isinstance(env_columns, dict):
            iso_env_cols = env_columns.get(iso, [])
        else:
            iso_env_cols = env_columns if env_columns else []

        if use_environmental_vars and len(iso_env_cols) > 0:
            available_env = [c for c in iso_env_cols if c in df_iso.columns]
            if len(available_env) == 0:
                if verbose:
                    print(f"[{iso}] No valid env columns — spatial-only GP.")
                U      = None
                X_full = X_coords
            else:
                U      = df_iso[available_env].values.astype(np.float32)
                X_full = np.hstack([X_coords, U])
        else:
            U      = None
            X_full = X_coords

        p_atm = U.shape[1] if U is not None else 0

        # ── [7] Cross-validated residuals ───────────────────────────────────
        # Computed BEFORE the final model so VRAM is cleanly available for CV
        # fold models first, then the full model.
        cv_residuals = None
        if test_for_fit:
            if verbose:
                print(f"[{iso}] Running {cv_folds}-fold CV for honest residuals …")
            cv_residuals = _compute_cv_residuals(
                X_full, y, mean, iso_env_cols, n_coords=2, p_atm=p_atm,
                n_iters=n_iters, lr=lr, verbose=verbose,
                noise_init=noise_init, n_folds=cv_folds
            )
            if verbose:
                print(f"    [CV] Saving CV residuals to CSV for {iso}...")
            

        # Save CV residuals to CSV for diagnostic inspection
        cv_resid_df = pd.DataFrame({
            'sample_idx': np.arange(len(cv_residuals)),
            'cv_residual': cv_residuals
        })
       
        # ────────────────────────────────────────────────────────────────────

        # Pinned host memory → fast async DMA to GPU
        X_full_t = (torch.from_numpy(X_full.astype(np.float32))
                    .pin_memory()
                    .to(device, non_blocking=True))
        y_t      = (torch.from_numpy(y.astype(np.float32))
                    .pin_memory()
                    .to(device, non_blocking=True))

        if device.type == "cuda":
            torch.cuda.synchronize()

        # Full model trained on all data (unchanged regardless of test_for_fit)
        model, lik, loss_hist = train_single_gp(
            X_full_t, y_t, mean,
            env_columns=iso_env_cols,
            n_iters=n_iters, lr=lr,
            n_coords=2,
            p_atm=p_atm,
            verbose=verbose,
            noise_init=noise_init
        )

        if model is not None:
            with torch.no_grad():
                Z = model.variational_strategy.inducing_points
                dists = torch.cdist(Z[:, :2], Z[:, :2])
                dists.fill_diagonal_(float('inf'))
                print(f"[{iso}] min inducing dist = {dists.min().item():.6f}")

                covar   = model.covar_module
                scale_k = None
                if hasattr(covar, 'kernels'):
                    scale_k = next((k for k in covar.kernels
                                if isinstance(k, gpytorch.kernels.ScaleKernel)), None)
                elif isinstance(covar, gpytorch.kernels.ScaleKernel):
                    scale_k = covar

                if scale_k is not None:
                    ls = scale_k.base_kernel.lengthscale.detach().cpu().numpy().ravel()
                    print(f"[{iso}] lengthscales = {ls}, "
                        f"outputscale = {scale_k.outputscale.item():.6f}")

        # ── Residual diagnostics ─────────────────────────────────────────────
        # Use CV residuals when available; fall back to in-sample for backwards
        # compatibility when test_for_fit=False.
        resid_for_test = np.array([])
        gp_noise_var   = 0.0
        p_normal       = 1.0
        p_studentt     = 1.0

        if model is not None and lik is not None:
            if test_for_fit and cv_residuals is not None:
                # Out-of-sample residuals from K-fold CV
                valid_mask     = ~np.isnan(cv_residuals)
                resid_for_test = cv_residuals[valid_mask].astype(np.float64)
                if verbose:
                    n_cv  = valid_mask.sum()
                    n_nan = (~valid_mask).sum()
                    print(f"[{iso}] Using {n_cv} CV residuals for diagnostics "
                          f"({n_nan} NaN folds excluded).")
            else:
                # Original in-sample path (test_for_fit=False)
                mu_train, _ = predict_gp_on_grid((model, lik), X_coords, U)
                raw_resid   = (y - mu_train.astype(np.float32))
                resid_for_test = raw_resid[~np.isnan(raw_resid)].astype(np.float64)

            if len(resid_for_test) >= 8:
                _, p_normal = normaltest(resid_for_test)
                df_val      = lik.deg_free.item() if hasattr(lik, 'deg_free') else 4.0
                df_fit, loc_fit, scale_fit = t.fit(resid_for_test, f0=df_val)
                resid_std   = (resid_for_test - loc_fit) / scale_fit
                statistic, p_studentt = kstest(resid_std, lambda x: t.cdf(x, df=df_val))

            if hasattr(lik, 'noise'):
                gp_noise_var = float(lik.noise.item())
        # ────────────────────────────────────────────────────────────────────

        if device.type == "cuda":
            torch.cuda.empty_cache()

        return iso, {
            'model':        model,
            'lik':          lik,
            'Xcoords':      X_coords,
            'U':            U,
            'loss_history': loss_hist,
            'residuals':    resid_for_test,          # used for diagnostics / plots
            'cv_residuals': cv_residuals,            # None if test_for_fit=False
            'test_for_fit': test_for_fit,            # bookkeeping flag
            'residual_var': float(np.var(resid_for_test)) if len(resid_for_test) > 0 else 0.0,
            'gp_noise_var': gp_noise_var,
            'p_normal':     p_normal,
            'p_studentt':   p_studentt,
            'k_statistic':   statistic 
        }

    except NotPSDError:
        print(f"[WARNING] [{iso}] Covariance not positive definite. Skipping.")
        traceback.print_exc()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return iso, None
    except RuntimeError as e:
        print(f"[WARNING] [{iso}] Torch runtime error: {e}. Skipping.")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return iso, None
    except Exception as e:
        print(f"[WARNING] [{iso}] Unexpected error: {e}. Skipping.")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return iso, None


# ---------------------------------------------------------------------------
# [4] Sequential GPU training loop
# ---------------------------------------------------------------------------
def train_per_isotope_gps_parallel(samples_df, isotopes, outfile, mean, env_columns,
                                   use_environmental_vars=False,
                                   n_iters=400, lr=0.05, verbose=False,
                                   n_jobs=-1, noise_init=1e-3,
                                   test_for_fit=False, cv_folds=5):
    # Duplicate index labels cause pandas boolean indexing to fail — reset defensively
    samples_df = samples_df.reset_index(drop=True)

    valid_isotopes = [
        iso for iso in isotopes
        if samples_df[iso].notna().sum() >= 3
    ]
    if len(valid_isotopes) == 0:
        return {}

    if test_for_fit:
        print(f"\n[test_for_fit=True] Will run {cv_folds}-fold CV per isotope for "
              f"honest residual diagnostics.\n"
              f"  Note: fold models use n_iters // 2 = {max(50, n_iters // 2)} iterations.\n"
              f"  Wall time will be roughly {cv_folds * 0.5 + 1:.1f}× longer than "
              f"test_for_fit=False.\n")

    results = {}
    for iso in tqdm(valid_isotopes, desc="Training GPs", unit="isotope"):
        iso_key, entry = _train_one_isotope(
            iso, samples_df, mean, use_environmental_vars,
            n_iters, lr, verbose, env_columns, noise_init,
            test_for_fit=test_for_fit,
            cv_folds=cv_folds
        )
        results[iso_key] = entry

        if verbose and device.type == "cuda":
            used  = torch.cuda.memory_allocated() / 1e6
            total = torch.cuda.get_device_properties(0).total_memory / 1e6
            print(f"  [{iso}] VRAM used: {used:.0f} / {total:.0f} MB")

    return results


# ---------------------------------------------------------------------------
# [6] Sequential grid prediction for all isotopes
# ---------------------------------------------------------------------------
@timer
def predict_all_isotopes_on_grid(trained_gps, A_coords, U_grid=None,
                                  env_columns=None, env_columns_flat=None):
    iso_list   = list(trained_gps.keys())
    n_grid     = A_coords.shape[0]
    col_to_idx = (
        {col: i for i, col in enumerate(env_columns_flat)}
        if U_grid is not None and env_columns_flat else {}
    )

    means = np.zeros((n_grid, len(iso_list)), dtype=np.float32)
    vars_ = np.zeros((n_grid, len(iso_list)), dtype=np.float32)

    for j, iso in enumerate(tqdm(iso_list, desc="Predicting on grid", unit="isotope")):
        entry = trained_gps[iso]
        model = entry['model']
        lik   = entry['lik']
        U_iso = None

        if U_grid is not None and env_columns is not None:
            iso_cols = (env_columns.get(iso, []) if isinstance(env_columns, dict)
                        else env_columns)
            if iso_cols and col_to_idx:
                idxs = [col_to_idx[c] for c in iso_cols if c in col_to_idx]
                if idxs:
                    U_iso = U_grid[:, idxs]

        if model is not None and lik is not None:
            torch.save(
                {"model": model.state_dict(), "lik": lik.state_dict(),
                 "env_columns": (env_columns.get(iso, [])
                                 if isinstance(env_columns, dict)
                                 else env_columns_flat)},
                f"models/gpr/{'envT' if env_columns is not None else 'envF'}/{iso}_model.pt"
            )

        mu, var = predict_gp_on_grid((model, lik), A_coords, U_iso)
        means[:, j] = mu
        vars_[:, j] = var

        if device.type == "cuda":
            torch.cuda.empty_cache()

    return means, vars_, iso_list


# ---------------------------------------------------------------------------
# Likelihood maps (unchanged)
# ---------------------------------------------------------------------------
def compute_likelihood_maps_for_sample(means, vars_, y_obs,
                                        trained_gps=None, iso_list=None):
    n_grid, m = means.shape
    liks      = np.ones((n_grid, m), dtype=np.float64)

    for j in range(m):
        if np.isnan(y_obs[j]):
            continue
        entry        = trained_gps[iso_list[j]] if trained_gps else {}
        residuals    = entry.get('residuals',    np.array([]))
        residual_var = entry.get('residual_var', 0.0)
        gp_noise_var = float(entry.get('gp_noise_var', 0.0))
        p_normal     = entry.get('p_normal',     1.0)

        adjusted_resid_var = max(0.0, residual_var - gp_noise_var)
        total_var = np.maximum(vars_[:, j], 1e-10)

        df = entry['lik'].deg_free.item() if entry.get('lik') else 4.0
        liks[:, j] = t.pdf(
            y_obs[j],
            df=df,
            loc=means[:, j],
            scale=np.sqrt(total_var)
        )
    return liks


# ---------------------------------------------------------------------------
# HPD helper (unchanged)
# ---------------------------------------------------------------------------
def hpd_mask_from_posterior(posterior, levels=[0.5, 0.75, 0.9, 0.95]):
    idx_sorted = np.argsort(-posterior)
    cum        = np.cumsum(posterior[idx_sorted])
    masks      = {}
    for lvl in levels:
        cutoff = np.searchsorted(cum, lvl, side='right')
        mask   = np.zeros_like(posterior, dtype=bool)
        if cutoff > 0:
            mask[idx_sorted[:cutoff]] = True
        masks[lvl] = mask
    return masks


# ---------------------------------------------------------------------------
# High-level pipeline runner
# ---------------------------------------------------------------------------
def run_gpr_pipeline(samples_df, isotopes, env_df, env_columns, test_samples_df, outfile,
                     use_environmental_vars=USE_ENV_VAR,
                     grid_resolution=GRID_RESOLUTION, n_iters=GPR_N_ITERS,
                     completeness_required=COMPLETENESS_REQUIRED, lr=GPR_LR,
                     plot_isoscapes_flag=PLOT_ISOSCAPES, bbox=BBOX,
                     prior_type=PRIOR_TYPE, verbose=VERBOSE, mean=GPR_MEAN,
                     plot_hpd=PLOT_HPD, noise_init=GPR_NOISE_INIT,
                     kde_distr=KDE_DISTR, correlation_threshold=CORRELATION_THRESHOLD,
                     test_for_fit=True, cv_folds=5, **kwargs):
    """
    Parameters
    ----------
    test_for_fit : bool, default False
        When True, residual diagnostics (normality tests, Student-t KS test,
        residual_var, and the inter-isotope correlation filter) are computed
        from K-fold cross-validated out-of-sample residuals rather than from
        in-sample training residuals.  The final deployed GP models are
        identical in both cases — only the diagnostic statistics differ.

        Recommended for any publication-quality analysis.  Adds roughly
        (cv_folds * 0.5) × training time per isotope.

    cv_folds : int, default 5
        Number of folds for cross-validated residuals.  Ignored when
        test_for_fit=False.
    """
    lat_min, lat_max, lon_min, lon_max = bbox
    lat_lin = np.round(np.linspace(lat_min, lat_max, grid_resolution), 9)
    lon_lin = np.round(np.linspace(lon_min, lon_max, grid_resolution), 9)
    Lon_grid, Lat_grid = np.meshgrid(lon_lin, lat_lin)
    A_coords = np.column_stack([Lat_grid.ravel(), Lon_grid.ravel()])
    n_grid   = A_coords.shape[0]
    extent   = [lon_min, lon_max, lat_min, lat_max]

    if isinstance(env_columns, dict):
        env_columns_flat = list(dict.fromkeys(
            col for cols in env_columns.values() for col in cols
        ))
    else:
        env_columns_flat = list(env_columns) if env_columns else []

    U_grid = (env_df[env_columns_flat].values.astype(np.float32)
              if use_environmental_vars and env_columns_flat else None)

    # Land mask
    land_mask_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data", "land_mask.npy"
    )
    if os.path.exists(land_mask_path):
        land_mask = np.load(land_mask_path)
        if land_mask.shape[0] != n_grid:
            land_mask = build_land_mask_natural_earth(A_coords, resolution='10m', bbox=bbox)
            np.save(land_mask_path, land_mask)
    else:
        land_mask = build_land_mask_natural_earth(A_coords, resolution='10m', bbox=bbox)
        os.makedirs(os.path.dirname(land_mask_path), exist_ok=True)
        np.save(land_mask_path, land_mask)

    # Training
    trained_gps = train_per_isotope_gps_parallel(
        samples_df, isotopes, outfile, mean,
        env_columns,
        use_environmental_vars=use_environmental_vars,
        n_iters=n_iters, lr=lr,
        verbose=verbose,
        n_jobs=os.cpu_count(),
        noise_init=noise_init,
        test_for_fit=test_for_fit,
        cv_folds=cv_folds
    )

    if DROP_CORRELATION:
        isotopes = drop_correlated_features(
            trained_gps, isotopes, samples_df,
            threshold=correlation_threshold,
            verbose=verbose
        )
        if len(isotopes) < len(list(trained_gps.keys())):
            trained_gps = {iso: trained_gps[iso] for iso in isotopes
                           if iso in trained_gps}

    if verbose:
        residuals_dict = {}
        for iso in isotopes:
            entry = trained_gps.get(iso)
            if entry is None or entry.get('model') is None:
                continue
            resid = entry.get('residuals', np.array([]))
            residuals_dict[iso] = resid

            if len(resid) >= 3:
                p_norm = entry.get('p_normal', 1.0)
                p_t    = entry.get('p_studentt', 1.0)
                flag_norm = " [NON-NORMAL]" if p_norm < 0.05 else ""
                flag_t    = " [WEAK T-FIT]" if p_t   < 0.05 else ""
                src_label = "(CV)" if entry.get('test_for_fit') else "(train)"
                print(f"  [{iso}] {src_label} "
                      f"Augustino-P p={p_norm:.4f}{flag_norm} "
                      f"| Student-t KS p={p_t:.4f}{flag_t}, "
                      f"KS statistic={entry.get('k_statistic', np.nan):.4f}")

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

        os.makedirs("figures/normal_distr", exist_ok=True)
        for iso in isotopes:
            from scipy import stats
            entry = trained_gps.get(iso)
            if entry is None:
                continue
            res = entry.get('residuals', np.array([]))
            if len(res) == 0:
                continue

            df       = entry['lik'].deg_free.item() if entry.get('lik') else 4.0
            p_normal = entry.get('p_normal', 1.0)
            src_label = "[CV out-of-sample]" if entry.get('test_for_fit') else "in-sample (train)"

            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].hist(res, bins=20, edgecolor='k', alpha=0.7)
            axes[0].grid(True)
            axes[0].set_title(f'{iso} residuals histogram {src_label} \n {"Env-GPR" if use_environmental_vars else "Non-Env-GPR"}', fontsize= 14)

            n         = len(res)
            quantiles = np.arange(1, n + 1) / (n + 1)

            if p_normal >= NORMALITY_ALPHA:
                dist      = stats.norm
                sparams   = ()
                title_str = f'{iso} Q-Q (Gaussian) \n {"Env-GPR" if use_environmental_vars else "Non-Env-GPR"}'
            else:
                dist      = stats.t
                sparams   = (df,)
                title_str = f'{iso} Q-Q (Student-t, df={df:.2f})] \n {"Env-GPR" if use_environmental_vars else "Non-Env-GPR"}'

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
            axes[1].set_xlabel('Theoretical quantiles', fontsize=15)
            axes[1].set_ylabel('Sample quantiles', fontsize=15)
            axes[1].set_title(title_str, fontsize=14)
            axes[1].legend(fontsize=15)
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(f'output/gpr/residuals/{"envT" if use_environmental_vars else "envF"}//{iso}_residual_diagnostics.png', dpi=150)
            plt.close()

        print("\n=== Learned df per isotope ===")
        for iso, entry in trained_gps.items():
            if entry and entry.get('lik'):
                print(f"{iso}: df = {entry['lik'].deg_free.item():.3f}")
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
        env_label = 'envT' if use_environmental_vars else 'envF'
        test_scores_df.to_csv(f'output/gpr/residuals//{env_label}//feature_test_scores.csv', index=False)
        print(f"\nSaved test scores for {len(test_scores)} features to output/gpr/residuals//{env_label}//feature_test_scores.csv")
    # Grid prediction
    means, vars_, iso_list = predict_all_isotopes_on_grid(
        trained_gps, A_coords, U_grid,
        env_columns=env_columns,
        env_columns_flat=env_columns_flat
    )

    prior  = np.where(land_mask, 1.0, 0.0)
    prior /= prior.sum()
    results = {}

    for idx, row in test_samples_df.reset_index(drop=True).iterrows():
        sample_name = f"sample_{idx}"
        y_obs       = np.array([row.get(iso, np.nan) for iso in iso_list], dtype=np.float64)
        test_lat    = row['Latitude']
        test_lon    = row['Longitude']

        if verbose:
            print(f"\nProcessing {sample_name}: lat={test_lat}, lon={test_lon}")

        log_liks = compute_likelihood_maps_for_sample(
            means, vars_, y_obs,
            trained_gps=trained_gps,
            iso_list=iso_list
        )

        iso_outputs = {}
        for j, iso in enumerate(iso_list):
            lik_land      = np.where(land_mask, np.exp(log_liks[:, j]), 0.0)
            s             = lik_land.sum()
            lik_land_norm = lik_land / s if s > 0 else lik_land
            out_landnorm  = (f"{outfile}/individual_maps/"
                             f"{sample_name}_{iso}_lik_landnorm.png")
            if plot_isoscapes_flag:
                save_tricontour_on_land(
                    A_coords, lik_land_norm, land_mask, extent, out_landnorm,
                    cmap='magma',
                    title=f"{sample_name} - {iso} likelihood (norm over land)"
                )
            iso_outputs[iso] = {'lik_land_norm': lik_land_norm,
                                'plot_landnorm': out_landnorm}

        posterior = compute_posterior(log_liks, land_mask, prior)

        out_post = f"{outfile}/{sample_name}_combined_posterior.png"
        if plot_isoscapes_flag:
            save_tricontour_on_land(
                A_coords, posterior, land_mask, extent, out_post,
                cmap='viridis',
                title=f"{sample_name} - Combined posterior (sea excluded)"
            )

        if np.all(~np.isfinite(posterior) | (posterior == 0)):
            print(f"[WARNING] {sample_name}: posterior is degenerate — skipping MAP.")
            results[sample_name] = {'distance_km': np.nan}
            continue

        mode_idx           = np.nanargmax(posterior)
        mode_coord         = A_coords[mode_idx]
        true_coord         = np.array([test_lat, test_lon])
        distance_haversine = haversine(
            (mode_coord[0], mode_coord[1]),
            (true_coord[0], true_coord[1]),
            unit='km'
        )

        if plot_hpd:
            masks  = hpd_mask_from_posterior(posterior, levels=[0.5, 0.9, 0.95])
            fig    = plt.figure(figsize=(10, 8))
            ax     = plt.axes(projection=ccrs.PlateCarree())
            add_coast_and_borders(ax)
            ax.set_extent(extent, crs=ccrs.PlateCarree())

            land_coords    = A_coords[land_mask]
            land_posterior = posterior[land_mask]
            triang = mtri.Triangulation(land_coords[:, 1], land_coords[:, 0])
            tcf    = ax.tricontourf(triang, land_posterior, levels=50,
                                    cmap='viridis', transform=ccrs.PlateCarree())
            plt.colorbar(tcf, ax=ax, label='Posterior')

            colors = {0.5: 'yellow', 0.9: 'orange', 0.95: 'red'}
            for lvl, mask in reversed(list(masks.items())):
                pts = mask & land_mask
                ax.scatter(A_coords[pts, 1], A_coords[pts, 0],
                           s=2, c=colors.get(lvl, 'white'), alpha=0.5,
                           transform=ccrs.PlateCarree(), label=f'HPD {int(lvl*100)}%')

            ax.scatter(true_coord[1], true_coord[0], c='green', s=80,
                       marker='s', edgecolors='black', label='True',
                       transform=ccrs.PlateCarree())
            ax.scatter(mode_coord[1], mode_coord[0], c='red', s=100,
                       marker='x', label='MAP', transform=ccrs.PlateCarree())
            ax.legend(loc='upper right')
            ax.set_title(f"{sample_name} - Combined posterior and HPD\n"
                         f"MAP dist = {distance_haversine:.4f} km")
            plt.savefig(f"{outfile}/{sample_name}_posterior_hpd.png",
                        bbox_inches='tight', dpi=300)
            plt.close()

        results[sample_name] = {
            'y_obs':          y_obs,
            'mode_coord':     mode_coord,
            'distance_km':    distance_haversine,
            'posterior':      posterior,
            'posterior_plot': out_post,
            'per_isotope':    iso_outputs,
            "real_lat":       test_lat,
            "real_lon":       test_lon,
            "pred_lat":       mode_coord[0],
            "pred_lon":       mode_coord[1],
        }

    return results


# ---------------------------------------------------------------------------
# Helpers (unchanged)
# ---------------------------------------------------------------------------
def _extract_features():
    flat = []
    for ft in FEATURE_TYPES:
        items = FEATURES_DICT[ft]
        if isinstance(items, list):
            flat.extend(items)
        else:
            flat.append(items)
    return flat


def contamination_checker(train_samples_df, test_samples_df):
    train_names = set(train_samples_df['matchname'])
    test_names  = set(test_samples_df['matchname'])
    overlap     = train_names.intersection(test_names)
    if overlap:
        print(f"Warning: {len(overlap)} overlapping matchname(s) found between "
              f"train and test sets: {overlap}")
    else:
        print("No contamination: train and test sets are disjoint on 'matchname'.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GPR provenance pipeline")
    parser.add_argument(
        "--test-for-fit", action="store_true", default=True,
        help=(
            "Compute residual diagnostics (normality tests, Student-t KS, "
            "correlation filter) using K-fold cross-validated out-of-sample "
            "residuals instead of in-sample training residuals.  Adds roughly "
            "cv_folds * 0.5× training time.  The deployed GP models are unchanged."
        )
    )
    parser.add_argument(
        "--cv-folds", type=int, default=5,
        help="Number of CV folds when --test-for-fit is set (default: 5)."
    )
    args = parser.parse_args()

    isotopes = _extract_features()

    samples = pd.read_csv(DATA_PATH)
    samples.columns = samples.columns.str.strip()
    samples = samples.replace("NA", np.nan)
    for col in isotopes + ['Latitude', 'Longitude'] + ENV_VARS:
        samples[col] = pd.to_numeric(
            samples[col].astype(str).str.strip(), errors='coerce'
        )

    env_df = pd.read_csv(GRID_PATH)
    env_df.columns = env_df.columns.str.strip()
    env_vars = ENV_VARS

    test_samples_df = samples.iloc[
        np.random.choice(len(samples), 5, replace=False)
    ].reset_index(drop=False)
    samples = samples.drop(test_samples_df['index']).reset_index(drop=True)

    if USE_ENV_VAR:
        for col in env_vars:
            scaler = StandardScaler()
            scaler.fit(env_df[[col]])
            env_df[col] = scaler.transform(env_df[[col]])
            if col in samples.columns:
                samples[col] = scaler.transform(samples[[col]])
            if col in test_samples_df.columns:
                test_samples_df[col] = scaler.transform(test_samples_df[[col]])

    for iso in isotopes:
        scaler = StandardScaler()
        scaler.fit(samples[[iso]])
        samples[iso]         = scaler.transform(samples[[iso]])
        test_samples_df[iso] = scaler.transform(test_samples_df[[iso]])

    cols_to_keep    = ['Latitude', 'Longitude', 'matchname'] + isotopes
    samples         = samples[cols_to_keep + (ENV_VARS if USE_ENV_VAR else [])].copy()
    test_samples_df = test_samples_df[cols_to_keep].copy()

    os.makedirs("checker", exist_ok=True)
    samples.to_csv("checker/train_samples.csv", index=False)
    test_samples_df.to_csv("checker/test_samples.csv", index=False)
    print("Saved train_samples.csv and test_samples.csv in checker/ folder")
    contamination_checker(samples, test_samples_df)

    samples.drop(columns=['matchname'], inplace=True)
    test_samples_df.drop(columns=['matchname'], inplace=True)

    results = run_gpr_pipeline(
        samples, isotopes,
        env_df, env_vars,
        test_samples_df,
        outfile="output/GPR",
        use_environmental_vars=USE_ENV_VAR,
        grid_resolution=GRID_RESOLUTION,
        n_iters=GPR_N_ITERS,
        completeness_required=COMPLETENESS_REQUIRED,
        lr=GPR_LR,
        plot_isoscapes_flag=PLOT_ISOSCAPES,
        bbox=BBOX,
        prior_type=PRIOR_TYPE,
        verbose=VERBOSE,
        plot_hpd=PLOT_HPD,
        mean=GPR_MEAN,
        test_for_fit=args.test_for_fit,
        cv_folds=args.cv_folds
    )

    for k, v in results.items():
        print(k, "MAP:", "dist_km:", v['distance_km'])

    avg_dist = np.mean([v['distance_km'] for v in results.values()
                        if not np.isnan(v['distance_km'])])
    print(f"Average MAP distance: {avg_dist:.4f} km")
    print("Plots & arrays in output/gpr/")