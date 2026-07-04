
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import torch
import gpytorch
from scipy.stats import normaltest, t
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KDTree
from sklearn.model_selection import KFold
import pyproj
from joblib import Parallel, delayed
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from linear_operator.utils.errors import NotPSDError
import time
from functools import wraps
import sys as _sys
import pickle
# geospatial
import geopandas as gpd
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io import shapereader
from shapely.geometry import Point, shape
from shapely.prepared import prep
import math 
from haversine import haversine, Unit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
#from rfgpr_speedup_gpu import apply_speedups, compute_posterior_gpu_safe
#apply_speedups(_sys.modules[__name__])
from Timbertracing_Thesis.studentt_gpr import  save_3panel_map

_PREDICT_BATCH_SIZE = 16_000

NORMALITY_ALPHA = 0.05


from Timbertracing_Thesis.config import (
    LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, GRID_RESOLUTION, DATA_PATH,
    ENV_VARS, FEATURES_DICT, FEATURE_TYPES, PER_TYPE_PARAMS, REGRESSION, TEST_METHOD, OUTPUT_FILE,
    GPR_N_ITERS, GPR_LR, PLOT_ISOSCAPES, PRIOR_TYPE, USE_ENV_VAR, VERBOSE, COMPLETENESS_REQUIRED,
    GPR_MEAN, GEO_DICT, CARDINAL_SITE_CLUSTERS, PLOT_HPD, MAIN_METHOD, VARIOGRAM_MODEL,
    PCA_ENABLED, N_COMPONENTS, KRIGING_METHOD, get_site_name, GPR_NOISE_INIT, GRID_PATH,
    DROP_CORRELATION, CORRELATION_THRESHOLD
)
from Timbertracing_Thesis.studentt_gpr import build_land_mask_natural_earth, drop_correlated_features, spatial_signal_ratio
import sys
import matplotlib.tri as mtri
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
import warnings
from tqdm import tqdm

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("output/gpr", exist_ok=True)

BBOX = (LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if device.type == "cuda":
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[GPU] Using {torch.cuda.get_device_name(0)}")
    print(f"[GPU] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("[GPU] CUDA not available — running on CPU")

def _inverse_transform_iso(values, iso, scalers):
    """
    Reverse StandardScaler → IsotopeTransformer (Yeo-Johnson / SNP) for one isotope.
    Falls back silently if scalers is None or iso is missing.
    Returns values in original measurement units.
    """
    if scalers is None:
        return values
    out = values.copy().astype(np.float64)

    std_scaler = scalers.get(f"{iso}_standard")
    if std_scaler is not None:
        out = std_scaler.inverse_transform(out.reshape(-1, 1)).ravel()

    iso_transformer = scalers.get(f"{iso}_isotope")
    if iso_transformer is not None and hasattr(iso_transformer, "inverse_transform"):
            out = iso_transformer.inverse_transform(iso, out.reshape(-1, 1)).ravel()


    return out


def run_cv_regression(
    samples_df, test_samples_df, isotopes, outfile, mean,
    env_columns, use_environmental_vars, n_iters, lr,
    noise_init, per_type_params, trained_gps, n_splits=10,
    main_method=MAIN_METHOD, scalers=None          # ← added scalers
):

    outdir = (f"output/{main_method}/pred_vs_real/"
              f"{'envT' if use_environmental_vars else 'envF'}")
    os.makedirs(outdir, exist_ok=True)

    # ─────────────────────────────────────────────────────────────
    # COMBINE DATA
    # ─────────────────────────────────────────────────────────────
    full_df = pd.concat(
        [samples_df, test_samples_df], ignore_index=True
    ).reset_index(drop=True)

    # ============================================================
    # 1. TRAIN (SEEN DATA)
    # ============================================================
    print("\n=== TRAIN (seen data) ===")

    train_per_iso = {}
    y_true_train_all = []
    y_pred_train_all = []

    for iso in isotopes:
        entry = trained_gps.get(iso)
        if entry is None or entry.get("model") is None:
            continue

        df_iso = full_df[~full_df[iso].isna()].copy()
        if len(df_iso) < 3:
            continue

        X_coords = np.vstack([
            df_iso["Latitude"].values,
            df_iso["Longitude"].values
        ]).T

        y_true_scaled = df_iso[iso].values.astype(np.float32)

        # ── ENV HANDLING ──────────────────────────────────────────
        U = None
        iso_cols  = entry.get("env_cols", [])
        rf_model  = entry.get("rf_model")
        print(iso, "env columns:", iso_cols)

        if use_environmental_vars and iso_cols:
            U = np.zeros((len(df_iso), len(iso_cols)), dtype=np.float32)
            for i, col in enumerate(iso_cols):
                U[:, i] = df_iso[col].values.astype(np.float32) if col in df_iso.columns else 0.0

        y_pred_scaled, var_pred = predict_rfgp_on_grid(
            (entry["model"], entry["lik"]),
            rf_model,
            X_coords,
            U
        )

        mask = np.isfinite(y_true_scaled) & np.isfinite(y_pred_scaled)
        yt_scaled, yp_scaled, vp_scaled = (
            y_true_scaled[mask], y_pred_scaled[mask], var_pred[mask]
        )

        if len(yt_scaled) < 2:
            continue

        # ── Inverse transform ─────────────────────────────────────
        yt = _inverse_transform_iso(yt_scaled, iso, scalers)
        yp = _inverse_transform_iso(yp_scaled, iso, scalers)

        std_scaler = scalers.get(f"{iso}_standard") if scalers else None
        if std_scaler is not None and hasattr(std_scaler, "scale_"):
            vp = vp_scaled * (float(std_scaler.scale_[0]) ** 2)
        else:
            vp = vp_scaled

        # ── Metrics in original units ─────────────────────────────
        rmse   = np.sqrt(np.mean((yt - yp) ** 2))
        ss_res = np.sum((yt - yp) ** 2)
        ss_tot = np.sum((yt - np.mean(yt)) ** 2)
        r2     = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        train_per_iso[iso] = {
            "rmse_train": rmse,
            "r2_train":   r2,
            "y_true":     yt,
            "y_pred":     yp,
            "y_var":      vp,
        }

        y_true_train_all.append(yt)
        y_pred_train_all.append(yp)

    # ── TRAIN PLOTS PER ISOTOPE ───────────────────────────────────
    for iso, d in train_per_iso.items():
        yt, yp, vp = d["y_true"], d["y_pred"], d["y_var"]

        sort_idx = np.argsort(yt)
        yt_s     = yt[sort_idx]
        yp_s     = yp[sort_idx]
        err_s    = np.sqrt(np.maximum(vp[sort_idx], 0.0))

        lims = [min(yt_s.min(), (yp_s - 1.96*err_s).min()),
                max(yt_s.max(), (yp_s + 1.96*err_s).max())]

        plt.figure(figsize=(6, 6))
        plt.fill_between(yt_s, yp_s - 1.96*err_s, yp_s + 1.96*err_s,
                         alpha=0.25, color='steelblue', label='95% CI')
        plt.scatter(yt_s, yp_s, s=18, alpha=0.6, zorder=3, label='Predicted')
        plt.plot(lims, lims, 'r--', label='1:1 line')
        plt.xlabel("True", fontsize=15)
        plt.ylabel("Predicted", fontsize=15)
        plt.title(f"{iso} True vs Predicted\n[train]", fontsize=18)
        plt.text(0.95, 0.05, f"$R^2$={d['r2_train']:.3f}\nRMSE={d['rmse_train']:.3f}",
                 fontsize=14, color='red',
                 ha='right', va='bottom', transform=plt.gca().transAxes)
        plt.legend(fontsize=12, loc='upper left')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"{outdir}/{iso}_train.png", dpi=300)
        plt.close()

    # ── GLOBAL TRAIN PLOT ─────────────────────────────────────────
    if y_true_train_all:
        yt = np.concatenate(y_true_train_all)
        yp = np.concatenate(y_pred_train_all)

        ss_res = np.sum((yt - yp) ** 2)
        ss_tot = np.sum((yt - np.mean(yt)) ** 2)
        r2     = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        lims   = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]

        plt.figure(figsize=(6, 6))
        plt.scatter(yt, yp, alpha=0.3)
        plt.plot(lims, lims, 'r--')
        plt.title(f"All isotopes (train) R²={r2:.3f}")
        plt.xlabel("True");  plt.ylabel("Predicted")
        plt.grid(True);  plt.tight_layout()
        plt.savefig(f"{outdir}/global_train.png", dpi=300)
        plt.close()

    # ============================================================
    # 2. CROSS-VALIDATION (POOLED)
    # ============================================================
    print(f"\n=== {n_splits}-fold CV ===")

    kf      = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    indices = np.arange(len(full_df))

    iso_true = {iso: [] for iso in isotopes}
    iso_pred = {iso: [] for iso in isotopes}
    iso_var  = {iso: [] for iso in isotopes}

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(indices)):
        print(f"[CV] Fold {fold_idx+1}/{n_splits}")

        fold_train = full_df.iloc[train_idx].copy()
        fold_val   = full_df.iloc[val_idx].copy()

        fold_gps = train_per_isotope_gps_parallel(
            fold_train, isotopes, outfile, mean,
            env_columns,
            use_environmental_vars=use_environmental_vars,
            n_iters=n_iters, lr=lr,
            verbose=False,
            noise_init=noise_init,
            per_type_params=per_type_params,
        )

        for iso in isotopes:
            entry = fold_gps.get(iso)
            if entry is None or entry.get("model") is None:
                continue

            df_iso = fold_val[~fold_val[iso].isna()].copy()
            if len(df_iso) < 3:
                continue

            X_coords = np.vstack([
                df_iso["Latitude"].values,
                df_iso["Longitude"].values
            ]).T
            y_true = df_iso[iso].values.astype(np.float32)

            U        = None
            iso_cols = entry.get("env_cols", [])
            rf_model = entry.get("rf_model")

            if use_environmental_vars and iso_cols:
                U = np.zeros((len(df_iso), len(iso_cols)), dtype=np.float32)
                for i, col in enumerate(iso_cols):
                    U[:, i] = df_iso[col].values.astype(np.float32) if col in df_iso.columns else 0.0

            y_pred, var_pred = predict_rfgp_on_grid(
                (entry["model"], entry["lik"]),
                rf_model,
                X_coords,
                U
            )

            mask = np.isfinite(y_true) & np.isfinite(y_pred)
            iso_true[iso].append(y_true[mask])
            iso_pred[iso].append(y_pred[mask])
            iso_var[iso].append(var_pred[mask])

    # ============================================================
    # 3. CV POOLED PLOTS + METRICS
    # ============================================================
    cv_summary = []
    y_true_cv_all = []
    y_pred_cv_all = []

    for iso in isotopes:
        if not iso_true[iso]:
            continue

        yt_scaled = np.concatenate(iso_true[iso])
        yp_scaled = np.concatenate(iso_pred[iso])
        vp_scaled = np.concatenate(iso_var[iso])

        if len(yt_scaled) < 2:
            continue

        # ── Inverse transform ─────────────────────────────────────
        yt = _inverse_transform_iso(yt_scaled, iso, scalers)
        yp = _inverse_transform_iso(yp_scaled, iso, scalers)

        std_scaler = scalers.get(f"{iso}_standard") if scalers else None
        if std_scaler is not None and hasattr(std_scaler, "scale_"):
            vp = vp_scaled * (float(std_scaler.scale_[0]) ** 2)
        else:
            vp = vp_scaled

        # ── Metrics in original units ─────────────────────────────
        ss_res = np.sum((yt - yp) ** 2)
        ss_tot = np.sum((yt - np.mean(yt)) ** 2)
        r2     = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        rmse   = np.sqrt(np.mean((yt - yp) ** 2))

        print(f"[CV] {iso}: R²={r2:.3f}  RMSE={rmse:.4f}")

        cv_summary.append({"isotope": iso, "rmse_cv": rmse, "r2_cv": r2})
        y_true_cv_all.append(yt)
        y_pred_cv_all.append(yp)

        # ── Per-iso CV plot ───────────────────────────────────────
        sort_idx = np.argsort(yt)
        yt_s     = yt[sort_idx]
        yp_s     = yp[sort_idx]
        err_s    = np.sqrt(np.maximum(vp[sort_idx], 0.0))

        lims = [min(yt_s.min(), (yp_s - 1.96*err_s).min()),
                max(yt_s.max(), (yp_s + 1.96*err_s).max())]

        plt.figure(figsize=(6, 6))
        plt.fill_between(yt_s, yp_s - 1.96*err_s, yp_s + 1.96*err_s,
                         alpha=0.25, color='steelblue', label='95% CI')
        plt.scatter(yt_s, yp_s, s=18, alpha=0.6, zorder=3, label='Predicted')
        plt.plot(lims, lims, 'r--', label='1:1 line')
        plt.xlabel("True", fontsize=15)
        plt.ylabel("Predicted", fontsize=15)
        plt.title(f"{iso} True vs Predicted\n[CV pooled]", fontsize=18)
        plt.text(0.95, 0.05, f"$R^2$={r2:.3f}\nRMSE={rmse:.3f}",
                 fontsize=14, color='red',
                 ha='right', va='bottom', transform=plt.gca().transAxes)
        plt.legend(fontsize=12, loc='upper left')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"{outdir}/{iso}_cvpooled.png", dpi=300)
        plt.close()

    # ── GLOBAL CV PLOT ────────────────────────────────────────────
    if y_true_cv_all:
        yt = np.concatenate(y_true_cv_all)
        yp = np.concatenate(y_pred_cv_all)

        ss_res = np.sum((yt - yp) ** 2)
        ss_tot = np.sum((yt - np.mean(yt)) ** 2)
        r2     = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        lims   = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]

        plt.figure(figsize=(6, 6))
        plt.scatter(yt, yp, alpha=0.3)
        plt.plot(lims, lims, 'r--')
        plt.title(f"All isotopes (CV pooled) R²={r2:.3f}")
        plt.xlabel("True");  plt.ylabel("Predicted")
        plt.grid(True);  plt.tight_layout()
        plt.savefig(f"{outdir}/global_cv.png", dpi=300)
        plt.close()

    # ============================================================
    # 4. FINAL CSV
    # ============================================================
    train_df = (
        pd.DataFrame.from_dict(train_per_iso, orient="index")
          .reset_index()
          .rename(columns={"index": "isotope"})
    )
    cv_df    = pd.DataFrame(cv_summary)
    final_df = (
        train_df.merge(cv_df, on="isotope", how="inner")
                [["isotope", "rmse_train", "r2_train", "rmse_cv", "r2_cv"]]
    )

    final_df.to_csv(f"output/{main_method}/final_metrics.csv", index=False)
    print(f"\nSaved final metrics → output/{main_method}/final_metrics.csv")

# ---------------------------------------------------------------------------
# GP model — ApproximateGP with Student-t likelihood (spatial only, Matérn on lat/lon)
# ---------------------------------------------------------------------------
class SingleIsoGPModel(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points, mean='constant', matern_nu=2.5):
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
        elif mean == "zero":
            self.mean_module = gpytorch.means.ZeroMean()
        else:
            self.mean_module = gpytorch.means.ZeroMean()

        # FETCH OPTUNA'S PATCHED VARIABLE (Fallback to argument if not doing HPO)
        import sys as _sys
        _nu = getattr(_sys.modules[__name__], '_MATERN_NU', matern_nu)

        matern = gpytorch.kernels.MaternKernel(nu=_nu, ard_num_dims=2)  
        self.covar_module = gpytorch.kernels.ScaleKernel(matern)

    def forward(self, x):
        mean_x  = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


# ---------------------------------------------------------------------------
# RF training helper
# ---------------------------------------------------------------------------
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
# GP training helper — Student-t likelihood via VariationalELBO
# ---------------------------------------------------------------------------
def train_single_gp(train_x, train_y, mean, n_iters=300, lr=0.05,
                    noise_init=None, matern_nu=1.5, verbose=False): 
    """
    train_x : (N, 2) torch tensor — [lat, lon]
    train_y : (N,)   torch tensor — residuals (Y - RF(env))
    """
    # Import here to avoid circular dependency when used as a patch
    from Timbertracing_Thesis.rf_studentt import SingleIsoGPModel

    if train_x.shape[0] < 3:
        if verbose:
            print("Not enough training points for GP (need >=3). Skipping.")
        return None, None, []

    likelihood = gpytorch.likelihoods.StudentTLikelihood(
        deg_free_constraint=gpytorch.constraints.Interval(2.1, 30.0)
    ).to(device)

    with torch.no_grad():
        likelihood.deg_free.fill_(4.0)
        if noise_init is not None:          # ← add this
            likelihood.noise = noise_init

    n_inducing      = min(500, train_x.shape[0])
    inducing_points = train_x[:n_inducing].clone()
    model           = SingleIsoGPModel(
        inducing_points, mean=mean, matern_nu=matern_nu   # ← add matern_nu
    ).to(device)
    model.train()
    likelihood.train()

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(likelihood.parameters()), lr=lr
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_iters)
    mll       = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=train_y.size(0))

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
            scheduler.step()
            loss_history.append(loss.item())

            if verbose and (i % max(1, n_iters // 10) == 0 or i == n_iters - 1):
                print(f"  Iter {i+1}/{n_iters} - Loss: {loss.item():.4f} "
                      f"| df: {likelihood.deg_free.item():.3f} "
                      f"| lr: {scheduler.get_last_lr()[0]:.5f}")

    model.eval()
    likelihood.eval()
    return model, likelihood, loss_history


# ---------------------------------------------------------------------------
# Grid prediction (GP residual + RF drift)
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_rfgp_on_grid(model_lik_tuple, rf_model, A_coords, U_grid=None, batch_size=_PREDICT_BATCH_SIZE):

    model, lik = model_lik_tuple
    n_grid = A_coords.shape[0]


    if model is None or lik is None or rf_model is None:
        return np.full(n_grid, np.nan), np.full(n_grid, np.nan)

    # Combine spatial + covariates
    X_full = A_coords if U_grid is None else np.hstack([A_coords, U_grid])

    means_gpu = torch.zeros(n_grid, device=device, dtype=torch.float32)
    vars_gpu  = torch.zeros(n_grid, device=device, dtype=torch.float32)

    for i in range(0, n_grid, batch_size):
        end_idx = min(i + batch_size, n_grid)

       
        A_batch = A_coords[i:end_idx]
        U_batch = None if U_grid is None else U_grid[i:end_idx]

        # -------------------------------
        # 🌳 RF → env only
        # -------------------------------
        if U_batch is not None and rf_model is not None:
            rf_mean = rf_model.predict(U_batch.astype(np.float32))
        elif rf_model is None:
            rf_mean = np.zeros(len(A_batch), dtype=np.float32)
        else:
            rf_mean = np.zeros(len(A_batch), dtype=np.float32)

# -------------------------------
# 🔵 GP → coords only
# -------------------------------
        X_batch = torch.from_numpy(A_batch.astype(np.float32)).pin_memory().to(device, non_blocking=True)

        with gpytorch.settings.fast_pred_var(True), \
            gpytorch.settings.cholesky_jitter(1e-3):

            f_pred = model(X_batch)

            gp_mean = f_pred.mean
            gp_var  = f_pred.variance

        
            # Combine

            # Noise (Student-t corrected)
            

            noise = lik.noise.item()
            if hasattr(lik, "deg_free"):
                df = lik.deg_free.item()
                if df > 2:
                    noise = noise * (df / (df - 2))
            var_t = gp_var + noise

            mean_t = gp_mean + torch.from_numpy(rf_mean).to(device)
            means_gpu[i:end_idx] = mean_t
            vars_gpu[i:end_idx]  = var_t
                

    return means_gpu.cpu().numpy(), vars_gpu.cpu().numpy()


# ---------------------------------------------------------------------------
# Utilities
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


def hpd_mask_from_posterior(posterior, levels=[0.5, 0.75, 0.9, 0.95]):
    idx_sorted = np.argsort(-posterior)
    cum        = np.cumsum(posterior[idx_sorted])
    masks      = {}
    for lvl in levels:
        cutoff               = np.searchsorted(cum, lvl, side='right')
        mask                 = np.zeros_like(posterior, dtype=bool)
        if cutoff > 0:
            mask[idx_sorted[:cutoff]] = True
        masks[lvl] = mask
    return masks


def plot_all_gp_losses(trained_gps, outpath="output/gpr/gp_loss_all_isotopes.png"):
    pass


def contamination_checker(train_samples_df, test_samples_df):
    train_names = set(train_samples_df['matchname'])
    test_names  = set(test_samples_df['matchname'])
    overlap     = train_names.intersection(test_names)
    if overlap:
        print(f"Warning: {len(overlap)} overlapping matchname(s) between "
              f"train and test: {overlap}")
    else:
        print("No contamination: train and test sets are disjoint.")


# ---------------------------------------------------------------------------
# Per-isotope training worker
# ---------------------------------------------------------------------------def _train_one_isotope(iso, samples_df, mean, use_environmental_vars,
def _train_one_isotope(iso, samples_df, mean, use_environmental_vars,
                       n_iters, lr, verbose, env_columns,
                       noise_init=None, per_type_params=None):
    try:
        from Timbertracing_Thesis.config import GPR_LR, GPR_N_ITERS
        
        # ── Resolve per-type hyperparams ──────────────────────────────────────
        iso_params = {}
        if per_type_params:
            for ftype, flist in FEATURES_DICT.items():
                members = flist if isinstance(flist, list) else [flist]
                if iso in members and ftype in per_type_params:
                    iso_params = per_type_params[ftype]
                    break

        # GP hyperparams: If the passed argument differs from the global config, 
        # it means Optuna overrode it. Otherwise, fallback to the per-type dictionary.
        iso_lr         = lr if lr != GPR_LR else iso_params.get("lr", lr)
        iso_n_iters    = n_iters if n_iters != GPR_N_ITERS else iso_params.get("n_iters", n_iters)
        iso_noise_init = noise_init if noise_init is not None else iso_params.get("noise_init", None)
        
        # Matern nu is now handled directly inside SingleIsoGPModel
        iso_matern_nu  = iso_params.get("matern_nu", 2.5)

        # RF hyperparams - Optuna patches the train_rf function entirely, so these 
        # will act as fallbacks for standard (non-HPO) runs.
        iso_rf_n_est   = iso_params.get("rf_n_estimators",  400)
        iso_rf_minleaf = iso_params.get("rf_min_samples",   9)
        iso_rf_maxfeat = iso_params.get("rf_max_features",  "log2")
        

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
        if use_environmental_vars and len(iso_env_cols) > 0:
            available_env = [c for c in iso_env_cols if c in df_iso.columns]

            if len(available_env) == 0:
                if verbose:
                    print(f"[{iso}] No valid env cols found, falling back to GP-only.")
            else:
                U         = df_iso[available_env].values.astype(np.float32)
                valid_env = ~np.isnan(U).any(axis=1)

                if valid_env.sum() >= 3:
                    rf_model = train_rf(             # ← now forwards RF params
                        U[valid_env], y[valid_env],
                        n_estimators=iso_rf_n_est,
                        min_samples_leaf=iso_rf_minleaf,
                        max_features=iso_rf_maxfeat,
                    )

                    os.makedirs("models/RF_GPR", exist_ok=True)
                    save_models = False
                    if save_models:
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

        # ── Step 2: GP on residuals ───────────────────────────────────────────
        resid_for_test = residuals[~np.isnan(residuals)].astype(np.float64)

        X_coords_t  = torch.from_numpy(X_coords.astype(np.float32)).pin_memory().to(device, non_blocking=True)
        residuals_t = torch.from_numpy(residuals.astype(np.float32)).pin_memory().to(device, non_blocking=True)

        model, lik, loss_hist = train_single_gp(
            X_coords_t, residuals_t,
            mean="zero",
            n_iters=iso_n_iters,        # ← per-type
            lr=iso_lr,                  # ← per-type
            noise_init=iso_noise_init,  # ← per-type
            matern_nu=iso_matern_nu,    # ← per-type
            verbose=verbose,
        )

        gp_noise_var = float(lik.noise.item()) if lik is not None and hasattr(lik, 'noise') else 0.0

        return iso, {
            'model':        model,
            'lik':          lik,
            'rf_model':     rf_model,
            'Xcoords':      X_coords,
            'loss_history': loss_hist,
            'env_cols':     available_env,
            'residuals':    resid_for_test,
            'residual_var': float(np.var(resid_for_test)) if len(resid_for_test) > 0 else 0.0,
            'gp_noise_var': gp_noise_var,
        }

    except NotPSDError:
        print(f"[WARNING] [{iso}] Covariance not PSD. Skipping.")
        return iso, None
    except RuntimeError as e:
        print(f"[WARNING] [{iso}] Torch runtime error: {e}. Skipping.")
        return iso, None
    except Exception as e:
        print(f"[WARNING] [{iso}] Unexpected error: {e}. Skipping.")
        return iso, None

# ---------------------------------------------------------------------------
# Parallel training
# ---------------------------------------------------------------------------
@timer
def train_per_isotope_gps_parallel(samples_df, isotopes, outfile, mean, env_columns,
                                   use_environmental_vars=False,
                                   n_iters=400, lr=0.05, verbose=False,
                                   n_jobs=-1,
                                   noise_init=None,           # ← new
                                   per_type_params=None):     # ← new
    valid_isotopes = [
        iso for iso in isotopes
        if samples_df[~samples_df[iso].isna()].shape[0] >= 3
    ]
    if len(valid_isotopes) == 0:
        return {}

    results = {}
    for iso in tqdm(valid_isotopes, desc="Training GPs", unit="isotope"):
        iso_key, entry = _train_one_isotope(
            iso, samples_df, mean, use_environmental_vars,
            n_iters, lr, verbose, env_columns,
            noise_init=noise_init,           # ← forwarded
            per_type_params=per_type_params, # ← forwarded
        )
        results[iso_key] = entry

        if verbose and device.type == "cuda":
            used  = torch.cuda.memory_allocated() / 1e6
            total = torch.cuda.get_device_properties(0).total_memory / 1e6
            print(f"  [{iso}] VRAM used: {used:.0f} / {total:.0f} MB")

    return results


# ---------------------------------------------------------------------------
# Grid prediction for all isotopes
# ---------------------------------------------------------------------------
@timer
def predict_all_isotopes_on_grid_rfgp(trained_models, A_coords, U_grid=None,
                                      env_columns=None, env_columns_flat=None):

    iso_list   = list(trained_models.keys())
    n_grid     = A_coords.shape[0]

    col_to_idx = (
        {col: i for i, col in enumerate(env_columns_flat)}
        if U_grid is not None and env_columns_flat else {}
    )

    means = np.zeros((n_grid, len(iso_list)), dtype=np.float32)
    vars_ = np.zeros((n_grid, len(iso_list)), dtype=np.float32)

    for j, iso in enumerate(tqdm(iso_list, desc="Predicting on grid (RF+GP)", unit="isotope")):

        entry = trained_models[iso]

        model    = entry['model']
        lik      = entry['lik']
        rf_model = entry['rf_model']   # 👈 IMPORTANT

        U_iso = None

        # -------------------------------
        # Select isotope-specific features
        # -------------------------------
        if U_grid is not None and env_columns is not None:
            iso_cols = (env_columns.get(iso, []) if isinstance(env_columns, dict)
                        else env_columns)

            if iso_cols and col_to_idx:
                idxs = [col_to_idx[c] for c in iso_cols if c in col_to_idx]
                if idxs:
                    U_iso = U_grid[:, idxs]

        # -------------------------------
        # Optional: save model
        # -------------------------------
        if model is not None and lik is not None:
            env_tag = 'envT' if env_columns is not None else 'envF'
            save_dir = f"models/RF_GPR/{env_tag}"
            os.makedirs(save_dir, exist_ok=True)          # ← was missing
            torch.save(
                {
                    "model": model.state_dict(),
                    "lik":   lik.state_dict(),
                    "env_columns": iso_cols if 'iso_cols' in locals() else None
                },
                f"{save_dir}/{iso}_model.pt"
            )

        # -------------------------------
        # 🔥 Prediction (NO parallelism)
        # -------------------------------
        mu, var = predict_rfgp_on_grid(
            (model, lik),
            rf_model,
            A_coords,
            U_iso
        )

        means[:, j] = mu
        vars_[:, j] = var

        # -------------------------------
        #  free GPU memory
        # -------------------------------
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return means, vars_, iso_list


# ---------------------------------------------------------------------------
# Likelihood maps — Student-t per isotope
#
# Uses the deg_free learned per-isotope by the StudentTLikelihood.
# t.pdf(y_obs | df, loc=GP_mean, scale=sqrt(GP_var)) gives a heavier-tailed,
# outlier-robust likelihood compared to a Gaussian.
# ---------------------------------------------------------------------------
"""def compute_likelihood_maps_for_sample(means, vars_, y_obs,
                                        trained_gps=None, iso_list=None):
    n_grid, m = means.shape
    log_liks  = np.zeros((n_grid, m), dtype=np.float64)

    for j in range(m):
        if np.isnan(y_obs[j]):
            continue

        entry = trained_gps[iso_list[j]] if trained_gps else {}
        if entry is None:
            continue

        total_var = np.maximum(vars_[:, j], 1e-10)

        df = entry['lik'].deg_free.item() if entry.get('lik') else 4.0

        log_liks[:, j] = t.logpdf(
            y_obs[j],
            df=df,
            loc=means[:, j],
            scale=np.sqrt(total_var)
        )

    return log_liks"""

def compute_likelihood_maps_for_sample(means, vars_, y_obs,
                                        trained_gps=None, iso_list=None):

    n_grid, m = means.shape
    # [FIX-5] Use 0.0 (neutral in log-space, i.e. lik=1) instead of 1.0
    log_liks  = np.zeros((n_grid, m), dtype=np.float64)


    for j in range(m):
 
        if np.isnan(y_obs[j]):
            #raise ValueError(f"NaN isotope detected: j={j}, iso={iso_list[j]}, y_obs={y_obs}")
            continue                         # leave as 0.0 → exp(0)=1 → neutral

        entry = trained_gps.get(iso_list[j]) if trained_gps else {}
        if entry is None:
            continue

        if np.any(~np.isfinite(means[:, j])) or np.any(~np.isfinite(vars_[:, j])):
            continue

        residual_var = entry.get('residual_var', 0.0)
        gp_noise_var = float(entry.get('gp_noise_var', 0.0))

        total_var = np.maximum(vars_[:, j], 1e-10)

        df = entry['lik'].deg_free.item() if entry.get('lik') else 4.0

        # [FIX-5] Store LOG-pdf, not raw pdf
        log_liks[:, j] = t.logpdf(
            y_obs[j],
            df=df,
            loc=means[:, j],
            scale=np.sqrt(total_var)
        )

    return log_liks


def compute_posterior(log_liks: np.ndarray,
                      land_mask: np.ndarray,
                      prior: np.ndarray) -> np.ndarray:
    from scipy.special import logsumexp

    # Replace any non-finite log-liks with 0 (neutral — exp(0)=1, no contribution)
    log_liks = np.where(np.isfinite(log_liks), log_liks, 0.0)

    # Sum log-likelihoods across isotopes
    #log_lik             = log_liks.sum(axis=1)          # (n_grid,)
    log_lik = log_liks.sum(axis=1)
    
    log_lik[~land_mask] = -np.inf                        # zero out ocean

    # Incorporate prior in log-space
    log_prior = np.log(np.maximum(prior, 1e-300))
    log_post  = log_lik + log_prior                      # (n_grid,)

    # Numerically stable normalisation via logsumexp (scipy, works on ndarray)
    finite_mask = np.isfinite(log_post)
    if not finite_mask.any():
        # Degenerate posterior — fall back to uniform over land
        return np.where(land_mask, 1.0 / land_mask.sum(), 0.0)

    log_post -= logsumexp(log_post[finite_mask])         # shift by log-normaliser
    posterior = np.where(finite_mask, np.exp(log_post), 0.0)

    # Final safety normalisation (guards against float32 rounding)
    s = posterior.sum()
    if s > 0:
        return posterior / s
    else:
        return np.where(land_mask, 1.0 / land_mask.sum(), 0.0)
    



# ---------------------------------------------------------------------------
# High-level pipeline runner
# ---------------------------------------------------------------------------
@timer
def run_RF_gpr_pipeline(samples_df, isotopes, env_df, env_columns, test_samples_df,
                        outfile = "output/RF_GPR/",
                        use_environmental_vars=USE_ENV_VAR,
                        grid_resolution=GRID_RESOLUTION,
                        n_iters=GPR_N_ITERS,
                        completeness_required=COMPLETENESS_REQUIRED,
                        lr=GPR_LR,
                        plot_isoscapes_flag=PLOT_ISOSCAPES,
                        bbox=BBOX,
                        prior_type=PRIOR_TYPE,
                        verbose=VERBOSE,
                        mean=GPR_MEAN, fold = None, 
                        plot_hpd=PLOT_HPD, 
                        correlation_threshold=CORRELATION_THRESHOLD, regression = REGRESSION, 
                          per_type_params=PER_TYPE_PARAMS,scalers = None, 
                        noise_init = None):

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

    # ── land mask ─────────────────────────────────────────────────────────────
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

    if verbose:
        print(f"Grid pts: {n_grid}, land: {land_mask.sum()}, "
              f"ocean: {n_grid - land_mask.sum()}")

    # ── training ──────────────────────────────────────────────────────────────
    # inside run_RF_gpr_pipeline, replace the existing train_per_isotope_gps_parallel call:
    trained_gps = train_per_isotope_gps_parallel(
    samples_df, isotopes, outfile, mean,
    env_columns,
    use_environmental_vars=use_environmental_vars,
    n_iters=n_iters, lr=lr, verbose=verbose,
    n_jobs=os.cpu_count(),
    noise_init=noise_init,            # ← was missing
    per_type_params=per_type_params)  # ← was missing)


    if regression:
        run_cv_regression(
            samples_df             = samples_df,
            test_samples_df        = test_samples_df,
            isotopes               = isotopes,
            outfile                = outfile,
            mean                   = mean,
            env_columns            = env_columns,
            use_environmental_vars = use_environmental_vars,
            n_iters                = n_iters,
            lr                     = lr,
            per_type_params        = per_type_params,
            trained_gps            = trained_gps, 
            noise_init= None  , 
            scalers = scalers      )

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
        from scipy.stats import probplot
        residuals_dict = {}
        for iso in isotopes:
            entry = trained_gps.get(iso)
            if entry is None or entry.get('model') is None:
                continue
            resid = entry.get('residuals', np.array([]))
            residuals_dict[iso] = resid
            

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
        os.makedirs("figures/normal_distr", exist_ok=True)
        for iso in isotopes:
            from scipy import stats
            entry = trained_gps.get(iso)
            if entry is None:
                continue
            res = entry.get('residuals', np.array([]))
            if len(res) == 0:
                continue

            df = entry['lik'].deg_free.item() if entry.get('lik') else 4.0
            p_normal = entry.get('p_normal', 1.0)

            fig, axes = plt.subplots(1, 2, figsize=(10, 4))

            # Histogram of residuals
            axes[0].hist(res, bins=20, edgecolor='k', alpha=0.7)
            axes[0].grid(True)
            axes[0].set_title(f'{iso} residuals histogram')

            # Q-Q plot
            if p_normal >= NORMALITY_ALPHA:
                # Gaussian Q-Q
                stats.probplot(res, dist="norm", plot=axes[1])
                axes[1].set_title(f'{iso} Q-Q (Gaussian)')
            else:
                # Student-t Q-Q
                stats.probplot(res, dist=stats.t, sparams=(df,), plot=axes[1])
                axes[1].set_title(f'{iso} Q-Q (Student-t, df={df:.2f})')

            plt.tight_layout()
            plt.savefig(f'figures/normal_distr/{iso}_residual_diagnostics.png', dpi=150)
            plt.close()


    os.makedirs("models/RF_GPR", exist_ok=True)
    save_models = False
    if save_models: 
        with open("models/RF_GPR/kept_features.pkl", "wb") as f:
            pickle.dump(list(trained_gps.keys()), f)
        print(f"Saved kept_features.pkl with {len(trained_gps)} features.")

    if verbose:
        print("\n=== Learned df per isotope ===")
        for iso, entry in trained_gps.items():
            if entry and entry.get('lik'):
                print(f"  {iso}: df = {entry['lik'].deg_free.item():.3f}")
        print("Predicting per-isotope isoscapes on grid...")

    means, vars_, iso_list = predict_all_isotopes_on_grid_rfgp(
        trained_gps, A_coords, U_grid,
        env_columns=env_columns,
        env_columns_flat=env_columns_flat
    )

    prior          = np.where(land_mask, 1.0, 0.0)
    prior         /= prior.sum()
    results        = {}

    for idx, row in test_samples_df.reset_index(drop=True).iterrows():
        sample_name = f"sample_{idx}"
        y_obs       = np.array([row.get(iso, np.nan) for iso in iso_list], dtype=np.float64)
        test_lat    = row['Latitude']
        test_lon    = row['Longitude']
        sample_name = row['matchname']

        if verbose:
            print(f"\nProcessing {sample_name}: lat={test_lat}, lon={test_lon}")
                    

 
        log_liks = compute_likelihood_maps_for_sample(
            means, vars_, y_obs,
            trained_gps=trained_gps,
            iso_list=iso_list
        )
        posterior = compute_posterior(log_liks, land_mask, prior)
                

        if plot_isoscapes_flag and sample_name in ["32LO15"]:
            for j, iso in enumerate(iso_list):
                

                mean_map = means[:, j]
                var_map  = vars_[:, j]

                # ✅ correct per-isotope likelihood
                lik_map = log_liks[:, j]

                log_lj = log_liks[:, j]
                # shift to numeric stability, then exp
                log_lj_land = np.where(land_mask, log_lj, -np.inf)
                log_lj_land -= np.nanmax(log_lj_land)           # stabilize
                lik_prob = np.where(land_mask, np.exp(log_lj_land), 0.0)
                lik_land = lik_prob / (lik_prob.sum() + 1e-12) 

                # Apply land mask

                # Normalize (important for visualization)

                out_3panel = f"{sample_name}_{iso}_pred"#f"{outfile}/combined_maps/{sample_name}_{iso}_3panel.png"
                os.makedirs(f"{outfile}/combined_maps", exist_ok=True)

                save_3panel_map(
                    A_coords,
                    land_mask,
                    extent,
                    mean_map,
                    var_map,
                    lik_land,
                    out_3panel,
                    title_prefix=f"{sample_name} - Feature {iso}",
                    true_coord=(test_lat, test_lon)
                )
                    
                







        # ── MAP estimate ──────────────────────────────────────────────────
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
            masks = hpd_mask_from_posterior(posterior, levels=[0.5, 0.9, 0.95])
            fig   = plt.figure(figsize=(10, 8))
            ax    = plt.axes(projection=ccrs.PlateCarree())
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
                           transform=ccrs.PlateCarree(),
                           label=f'HPD {int(lvl*100)}%')

            ax.scatter(true_coord[1], true_coord[0], c='green', s=80,
                       marker='s', edgecolors='black', label='True',
                       transform=ccrs.PlateCarree())
            ax.scatter(mode_coord[1], mode_coord[0], c='red', s=100,
                       marker='x', label='MAP', transform=ccrs.PlateCarree())
            ax.legend(loc='upper right')
            ax.set_title(f"{sample_name} - Posterior & HPD | "
                         f"MAP dist = {distance_haversine:.1f} km")
            plt.savefig(f"{outfile}/{sample_name}_posterior_hpd.png",
                        bbox_inches='tight', dpi=300)
            plt.close()

        results[sample_name] = {    'distance_km': distance_haversine,
                                    'sample_name': row.get('matchname', sample_name),
                                    'real_lat':    test_lat,
                                    'real_lon':    test_lon,
                                    'pred_lat':    mode_coord[0],
                                    'pred_lon':    mode_coord[1],
                                }
        save_log = True
        if save_log:
            path = f"log_maps/{'RF_GPR'}/{'RND' if TEST_METHOD == 'KF_RND' else 'GRD' }/{fold}"
            print(path)
            if os.path.exists("log_maps"):
                os.makedirs(path, exist_ok=True)
            np.savez_compressed(f"{path}/{sample_name}.npz",
                log_L = log_liks.sum(axis=1).astype(np.float32),  # (n_grid,)
                coords = A_coords.astype(np.float32),             # (n_grid, 2)
                true_coord = np.array([test_lat, test_lon], dtype=np.float32),
                land_mask = land_mask.astype(np.bool_),
                sample_name = sample_name
            )
    return results


# ---------------------------------------------------------------------------
# Feature extraction helper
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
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

    test_idx        = np.random.choice(len(samples), 5, replace=False)
    test_samples_df = samples.iloc[test_idx].reset_index(drop=False)
    samples         = samples.drop(test_samples_df['index']).reset_index(drop=True)

    if USE_ENV_VAR:
        for col in ENV_VARS:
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

    cols_to_keep = ['Latitude', 'Longitude', 'matchname'] + isotopes
    samples         = samples[cols_to_keep + (ENV_VARS if USE_ENV_VAR else [])].copy()
    test_samples_df = test_samples_df[cols_to_keep].copy()

    os.makedirs("checker", exist_ok=True)
    samples.to_csv("checker/train_samples.csv", index=False)
    test_samples_df.to_csv("checker/test_samples.csv", index=False)
    contamination_checker(samples, test_samples_df)

    samples.drop(columns=['matchname'], inplace=True)
    test_samples_df.drop(columns=['matchname'], inplace=True)

    results = run_RF_gpr_pipeline(
        samples, isotopes,
        env_df, ENV_VARS,
        test_samples_df,
        outfile="output/RF_GPR",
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
        mean=GPR_MEAN
    )

    for k, v in results.items():
        print(k, "| MAP distance (km):", v['distance_km'])

    avg_dist = np.mean([v['distance_km'] for v in results.values()
                        if not np.isnan(v['distance_km'])])
    print(f"\nAverage MAP distance: {avg_dist:.1f} km")
    print("Plots saved in output/gpr/")