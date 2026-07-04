
import os
import traceback
import numpy as np
import pandas as pd
import torch
import gpytorch
from scipy.stats import norm, normaltest
from sklearn.neighbors import KDTree
from sklearn.model_selection import KFold
import pyproj
from scipy.stats import anderson
from scipy.stats import t as student_t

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
from sklearn.cluster import KMeans
from scipy.special import betaln          
from Timbertracing_Thesis.config import (
    LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, GRID_RESOLUTION, DATA_PATH,
    ENV_VARS, FEATURES_DICT, FEATURE_TYPES, PER_TYPE_PARAMS, TEST_METHOD, OUTPUT_FILE,
    GPR_N_ITERS, GPR_LR, PLOT_ISOSCAPES, PRIOR_TYPE, USE_ENV_VAR, VERBOSE, COMPLETENESS_REQUIRED,
    GPR_MEAN, GEO_DICT, CARDINAL_SITE_CLUSTERS, PLOT_HPD, MAIN_METHOD, VARIOGRAM_MODEL,
    PCA_ENABLED, DROP_CORRELATION, CORRELATION_THRESHOLD, N_COMPONENTS, KRIGING_METHOD,
    get_site_name, GPR_NOISE_INIT, GRID_PATH, KDE_DISTR, ISO_TYPE_MAP, REGRESSION
)
import matplotlib.tri as mtri
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from sklearn.preprocessing import StandardScaler
import warnings
from tqdm import tqdm

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=UserWarning)


def log_drop(sample_name, reason):
    print(f"[DROP SAMPLE] {sample_name} → {reason}")

# ── GPU global setup ─────────────────────────────────────────────────────────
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

from grid_and_data.build_land_mask  import build_land_mask_natural_earth

BBOX = (LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)
import sys as _sys

NORMALITY_ALPHA = 0.05
_PREDICT_BATCH_SIZE = 16_000


# ─────────────────────────────────────────────────────────────────────────────
def _inverse_transform_iso(values, iso, scalers):
    """
    Reverse StandardScaler → IsotopeTransformer (Yeo-Johnson / SNP) for one isotope.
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


# ─────────────────────────────────────────────────────────────────────────────
# [FIX-7]  Yeo-Johnson delta-method helper
# ─────────────────────────────────────────────────────────────────────────────
def _yj_derivative(x, lam):
    """
    Derivative of the Yeo-Johnson transform g(x; λ) with respect to x.
    Used for delta-method variance propagation: Var_orig ≈ Var_t / g'(μ_t)².
    """
    if lam != 0:
        # x >= 0 branch: g(x) = ((x+1)^λ - 1) / λ  →  g'(x) = (x+1)^(λ-1)
        pos_deriv = np.where(x >= 0, (x + 1.0) ** (lam - 1.0), np.nan)
    else:
        # lam == 0: g(x) = log(x+1)  →  g'(x) = 1/(x+1)
        pos_deriv = np.where(x >= 0, 1.0 / (x + 1.0), np.nan)

    if lam != 2:
        # x < 0 branch: g(x) = -((-x+1)^(2-λ) - 1)/(2-λ)  →  g'(x) = (-x+1)^(1-λ)
        neg_deriv = np.where(x < 0, (-x + 1.0) ** (1.0 - lam), np.nan)
    else:
        # lam == 2: g(x) = -log(-x+1)  →  g'(x) = 1/(-x+1)
        neg_deriv = np.where(x < 0, 1.0 / (-x + 1.0), np.nan)

    deriv = np.where(x >= 0, pos_deriv, neg_deriv)
    return deriv


def _propagate_variance_to_original(var_transformed, mu_transformed, iso, scalers):
    if scalers is None:
        return var_transformed

    var_out = var_transformed.copy().astype(np.float64)

    # Step 1: undo StandardScaler
    std_scaler = scalers.get(f"{iso}_standard")
    if std_scaler is not None and hasattr(std_scaler, "scale_"):
        sigma_sq = float(std_scaler.scale_[0]) ** 2
        var_out  = var_out * sigma_sq
        # mu_unstd is in YJ-transformed (but un-standardised) space
        mu_unstd = std_scaler.inverse_transform(
            mu_transformed.reshape(-1, 1)
        ).ravel()
    else:
        mu_unstd = mu_transformed.copy()

    # Step 2: undo Yeo-Johnson via IsotopeTransformer
    # scalers[f"{iso}_isotope"] is the shared IsotopeTransformer instance
    # .transformers is a dict {feat: PowerTransformer}
    iso_transformer = scalers.get(f"{iso}_isotope")
    if iso_transformer is not None:
        pt = iso_transformer.transformers.get(iso)   # PowerTransformer for this isotope
        if pt is not None and hasattr(pt, "lambdas_"):
            lam      = float(pt.lambdas_[0])
            deriv    = _yj_derivative(mu_unstd, lam)
            deriv_sq = deriv ** 2
            deriv_sq = np.where(np.abs(deriv_sq) > 1e-12, deriv_sq, 1e-12)
            var_out  = var_out / deriv_sq

    return var_out


# ─────────────────────────────────────────────────────────────────────────────
# [FIX-2]  run_cv_regression — removed dead `trained_gps` parameter
# ─────────────────────────────────────────────────────────────────────────────
def run_cv_regression(
    samples_df, test_samples_df, isotopes, outfile, mean,
    env_columns, use_environmental_vars, n_iters, lr,
    noise_init, per_type_params, n_splits=10,      
    main_method=MAIN_METHOD, scalers=None
):
    full_df = pd.concat([samples_df, test_samples_df], ignore_index=True).reset_index(drop=True)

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

            X_coords = np.vstack([df_iso["Latitude"].values,
                                   df_iso["Longitude"].values]).T
            y_true   = df_iso[iso].values.astype(np.float32)

            U        = None
            iso_cols = entry.get("env_columns", [])
            if use_environmental_vars and iso_cols:
                U = np.zeros((len(df_iso), len(iso_cols)), dtype=np.float32)
                for i, col in enumerate(iso_cols):
                    U[:, i] = df_iso[col].values.astype(np.float32) if col in df_iso.columns else 0.0

            y_pred, var_pred = predict_gp_on_grid(
                (entry["model"], entry["lik"]),
                X_coords,
                U
            )

            mask = np.isfinite(y_true) & np.isfinite(y_pred)
            iso_true[iso].append(y_true[mask])
            iso_pred[iso].append(y_pred[mask])
            iso_var[iso].append(var_pred[mask])

    # ── CV pooled plots per isotope ────────────────────────────────────────
    outdir = (f"output/{main_method}/pred_vs_real/"
              f"{'envT' if use_environmental_vars else 'envF'}")
    os.makedirs(outdir, exist_ok=True)

    for iso in isotopes:
        if not iso_true[iso]:
            continue

        yt_scaled = np.concatenate(iso_true[iso])
        yp_scaled = np.concatenate(iso_pred[iso])
        vp_scaled = np.concatenate(iso_var[iso])

        if len(yt_scaled) < 2:
            continue

        # ── Inverse transform to original units ──────────────────────────
        yt = _inverse_transform_iso(yt_scaled, iso, scalers)
        yp = _inverse_transform_iso(yp_scaled, iso, scalers)

        vp = _propagate_variance_to_original(vp_scaled, yp_scaled, iso, scalers)

        # ── Metrics in original units ────────────────────────────────────
        ss_res = np.sum((yt - yp) ** 2)
        ss_tot = np.sum((yt - np.mean(yt)) ** 2)
        r2     = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        rmse   = np.sqrt(np.mean((yt - yp) ** 2))

        print(f"[CV] {iso}: R²={r2:.3f}  RMSE={rmse:.4f} ")

        sort_idx = np.argsort(yt)
        yt_s     = yt[sort_idx]
        yp_s     = yp[sort_idx]
        err_s    = np.sqrt(np.maximum(vp[sort_idx], 0.0))

        lims = [min(yt_s.min(), (yp_s - 1.96*err_s).min()),
                max(yt_s.max(), (yp_s + 1.96*err_s).max())]

        plt.figure(figsize=(6, 6))
        plt.fill_between(
            yt_s,
            yp_s - 1.96 * err_s,
            yp_s + 1.96 * err_s,
            alpha=0.25, color='steelblue', label='95% CI'
        )
        plt.scatter(yt_s, yp_s, s=18, alpha=0.6, zorder=3, label='Predicted')
        plt.plot(lims, lims, 'r--', label='1:1 line')
        plt.xlabel("True ", fontsize=15)
        plt.ylabel("Predicted ", fontsize=15)
        plt.title(f"{iso} True vs Predicted\n[CV pooled]", fontsize=18)
        plt.text(0.95, 0.05, f"$R^2$={r2:.3f}\nRMSE={rmse:.3f}",
                 fontsize=14, color='red',
                 ha='right', va='bottom', transform=plt.gca().transAxes)
        plt.legend(fontsize=12, loc='upper left')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"{outdir}/{iso}_cvpooled.png", dpi=300)
        plt.close()


def evaluate_regression(trained_gps, df, isotopes,
                        env_columns=None,
                        use_environmental_vars=False,
                        label="test",
                        make_plots=True,
                        outdir="output/gpr/pred_vs_real"):
    outdir = f"{outdir}/{'envT' if use_environmental_vars else 'envF'}"
    os.makedirs(outdir, exist_ok=True)

    y_true_all, y_pred_all, var_all = [], [], []
    train_dict = {}

    for iso in isotopes:
        entry = trained_gps.get(iso)
        if entry is None or entry.get("model") is None:
            continue

        df_iso = df[~df[iso].isna()].copy()
        if len(df_iso) < 3:
            continue

        X_coords = np.vstack([df_iso["Latitude"].values,
                               df_iso["Longitude"].values]).T
        y_true   = df_iso[iso].values.astype(np.float32)

        U = None
        if use_environmental_vars and env_columns is not None:
            iso_cols  = entry.get("env_columns", [])
            available = [c for c in iso_cols if c in df_iso.columns]

            if len(available) == 0 and len(iso_cols) > 0:
                print(f"[evaluate_regression] WARNING [{iso}]: model was trained "
                      f"with env cols {iso_cols} but none are present in the "
                      f"evaluation dataframe (label='{label}'). Skipping.")
                continue

            if len(available) > 0:
                U = df_iso[available].values.astype(np.float32)

        expected_dim = entry["model"].variational_strategy.inducing_points.shape[1]
        actual_dim   = X_coords.shape[1] + (U.shape[1] if U is not None else 0)
        if expected_dim != actual_dim:
            print(f"[evaluate_regression] WARNING [{iso}]: dimension mismatch "
                  f"(model expects {expected_dim}, got {actual_dim}). Skipping.")
            continue

        y_pred, var_pred = predict_gp_on_grid(
            (entry["model"], entry["lik"]),
            X_coords,
            U
        )
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        mae  = np.mean(np.abs(y_true - y_pred))
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

        train_dict[iso] = {
            "rmse": rmse,
            "mae":  mae,
            "r2":   r2,
            "n":    len(y_true),
            "y_true": y_true,
            "y_pred": y_pred
        }

        y_err = np.sqrt(np.maximum(var_pred, 0.0))

        plt.figure(figsize=(6, 6))
        plt.errorbar(
            y_true, y_pred, yerr=y_err,
            fmt='o', markersize=3, alpha=0.35,
            ecolor='gray', elinewidth=0.6, capsize=0,
            label='Predicted ±1σ'
        )
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        plt.plot(lims, lims, 'k--', label='1:1 line', color="red")
        plt.xlabel("True", fontsize=15)
        plt.ylabel("Predicted", fontsize=15)
        plt.yticks(fontsize=12)
        plt.xticks(fontsize=12)
        plt.legend(loc='upper left', fontsize=15)
        plt.title(f"{iso} regression \nR²={r2:.3f}", fontsize=20)
        plt.grid(True)
        plt.savefig(f"{outdir}/{iso}_{label}.png", dpi=300)
        plt.close()

        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true_all.append(y_true[mask])
        y_pred_all.append(y_pred[mask])
        var_all.append(var_pred[mask])

    if len(y_true_all) == 0:
        return {}, {}, {"y_true": np.array([]), "y_pred": np.array([])}

    y_true_all = np.concatenate(y_true_all)
    y_pred_all = np.concatenate(y_pred_all)
    var_all    = np.concatenate(var_all)

    rmse = np.sqrt(np.mean((y_true_all - y_pred_all) ** 2))
    mae  = np.mean(np.abs(y_true_all - y_pred_all))
    ss_res = np.sum((y_true_all - y_pred_all) ** 2)
    ss_tot = np.sum((y_true_all - np.mean(y_true_all)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    print(f"\n[{label}] RMSE={rmse:.3f}, MAE={mae:.3f}, R²={r2:.3f}, N={len(y_true_all)}")

    if make_plots:
        y_err_all = np.sqrt(np.maximum(var_all, 0.0))

        plt.figure(figsize=(6, 6))
        plt.errorbar(
            y_true_all, y_pred_all, yerr=y_err_all,
            fmt='o', markersize=2.5, alpha=0.25,
            ecolor='gray', elinewidth=0.5, capsize=0,
            label='Predicted ±1σ'
        )

        vals = np.concatenate([y_true_all[np.isfinite(y_true_all)],
                                y_pred_all[np.isfinite(y_pred_all)]])
        q_lo, q_hi = np.nanpercentile(vals, [1, 99])
        span = max(q_hi - q_lo, 1e-6)
        pad = 0.05 * span
        lims = [q_lo - pad, q_hi + pad]
        lims = [-10, 10]
        plt.xlim(lims)
        plt.ylim(lims)
        plt.plot(lims, lims, 'k--', label='1:1 line', color="red")
        plt.xlabel("True", fontsize=15)
        plt.ylabel("Predicted", fontsize=15)
        plt.title(f"{label} regression all features \nR²={r2:.3f}", fontsize=20)
        plt.legend(loc='upper left', fontsize=11)
        plt.grid(True)
        plt.savefig(f"{outdir}/global_{label}.png", dpi=300)
        plt.close()

    return (
        {"rmse": rmse, "mae": mae, "r2": r2, "n": len(y_true_all)},
        train_dict,
        {"y_true": y_true_all, "y_pred": y_pred_all}
    )


def plot_uncertainty_calibration(y_true, y_pred, var_pred, outpath):
    error = (y_true - y_pred) ** 2
    plt.figure(figsize=(5, 5))
    plt.scatter(var_pred, error, alpha=0.4)
    plt.xlabel("Predicted variance")
    plt.ylabel("Squared error")
    lim = max(var_pred.max(), error.max())
    plt.plot([0, lim], [0, lim], 'r--', label='Ideal')
    plt.legend()
    plt.grid(True)
    plt.savefig(outpath, dpi=300)
    plt.close()


def compute_nll_studentt(y_true, y_pred, var_pred, deg_free=4.0):
    df = float(max(deg_free, 2.01))
    scale = np.sqrt(np.maximum(var_pred, 1e-10))
    return -float(np.mean(student_t.logpdf(y_true, df=df, loc=y_pred, scale=scale)))

def compute_crps(y_true, y_pred, var_pred, deg_free=4.0):
    df = float(max(deg_free, 2.01)) 
    sigma_scale = np.sqrt(np.maximum(var_pred, 1e-10) * (df - 2.0) / df)
    
    z = (y_true - y_pred) / sigma_scale

    # Ratio of beta functions:  √ν * B(½, (ν-1)/2) / B(½, ν/2)
    # In log-space: 0.5*log(ν) + betaln(0.5, (ν-1)/2) - betaln(0.5, ν/2)
    log_beta_ratio = (0.5 * np.log(df)
                      + betaln(0.5, (df - 1.0) / 2.0)
                      - betaln(0.5, df / 2.0))
    beta_ratio = np.exp(log_beta_ratio)

    crps_std = (
        z * (2.0 * t.cdf(z, df=df) - 1.0)
        + 2.0 * t.pdf(z, df=df) * (df + z ** 2) / (df - 1.0)
        - beta_ratio
    )

    return float(np.mean(sigma_scale * crps_std))


# ─────────────────────────────────────────────────────────────────────────────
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
            print(f"WARNING: Expected {self.num_dimensions} dims but got {x1.shape[-1]}")
        w2 = self.weights ** 2
        if diag:
            return torch.sum(w2 * x1 * x2, dim=-1)
        return (x1 * w2).matmul(x2.transpose(-1, -2))


def drop_correlated_features(trained_gps, isotopes, samples_df,
                              threshold=DROP_CORRELATION, verbose=False, per_type_params=None):
    residuals_dict = {}
    n_obs = {}
    signal_ratios = {}

    for iso in isotopes:
        entry = trained_gps.get(iso)
        if entry is None or entry.get('model') is None:
            continue
        df_iso   = samples_df[~samples_df[iso].isna()].copy()
        X_coords = np.vstack([df_iso["Latitude"].values,
                               df_iso["Longitude"].values]).T
        y_true   = df_iso[iso].values.astype(np.float32)
        mu_train, _ = predict_gp_on_grid(
            (entry['model'], entry['lik']), X_coords, entry.get('U')
        )
        resid = y_true - mu_train
        residuals_dict[iso] = pd.Series(resid, index=df_iso.index)
        n_obs[iso]          = len(y_true)
        signal_ratios[iso]  = spatial_signal_ratio(entry['model'], entry['lik'])

    if len(residuals_dict) < 2:
        return isotopes

    res_df = pd.DataFrame(residuals_dict).dropna()
    corr   = res_df.corr().abs()

    to_drop = set()
    pairs   = [
        (corr.loc[i, j], i, j)
        for idx_i, i in enumerate(corr.columns)
        for j in corr.columns[idx_i + 1:]
    ]
    pairs.sort(reverse=True)

    for r, iso1, iso2 in pairs:
        effective_threshold = threshold
        if per_type_params:
            t1 = per_type_params.get(ISO_TYPE_MAP.get(iso1, ''), {}).get('correlation_threshold', threshold)
            t2 = per_type_params.get(ISO_TYPE_MAP.get(iso2, ''), {}).get('correlation_threshold', threshold)
            effective_threshold = min(t1, t2)
        if r <= effective_threshold:
            break
        if iso1 in to_drop or iso2 in to_drop:
            continue
        sr1 = signal_ratios.get(iso1, 0.0)
        sr2 = signal_ratios.get(iso2, 0.0)
        if sr1 >= sr2:
            to_drop.add(iso2)
            if verbose:
                print(f"  Dropping {iso2} (r={r:.3f} with {iso1})")
        else:
            to_drop.add(iso1)
            if verbose:
                print(f"  Dropping {iso1} (r={r:.3f} with {iso2})")

    kept = [iso for iso in isotopes if iso not in to_drop]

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


class SingleIsoGPModel(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points, n_coords=2, p_atm=0, mean='constant', nu=1.5):
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
            inducing_points.size(0)
        )
        variational_strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, variational_distribution,
            learn_inducing_locations=True,
        )
        super().__init__(variational_strategy)

        input_dim = inducing_points.shape[1]
        if mean == "constant":
            self.mean_module = gpytorch.means.ConstantMean()
        else:
            self.mean_module = gpytorch.means.LinearMean(input_size=input_dim)
        
        
        

        matern = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.MaternKernel(nu=nu, ard_num_dims=2, active_dims=[0, 1])
        )
        matern.base_kernel.lengthscale_constraint = gpytorch.constraints.Interval(0.01, 5.0)

        if p_atm > 0:
            atm_active = list(range(n_coords, n_coords + p_atm))
            atm_kernel = PerFeatureLinearKernel(num_dimensions=p_atm, active_dims=atm_active)
            atm_kernel.register_constraint(
                "raw_weights",
                gpytorch.constraints.Interval(1e-4, 1)
            )
            self.covar_module = matern + atm_kernel
        else:
            self.covar_module = matern

    def forward(self, x):
        mean_x  = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


def plot_all_gp_losses(trained_gps, outpath="output/gpr/gp_loss_all_isotopes.png"):
    pass


def train_single_gp(train_x, train_y, mean, env_columns, n_iters=300, lr=0.05,
                    n_coords=2, p_atm=None, verbose=False, noise_init=1e-3, nu = 1.5):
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

    n_inducing     = min(200, train_x.shape[0])
    kmeans         = KMeans(n_clusters=n_inducing, random_state=42).fit(train_x.cpu().numpy())
    inducing_points = torch.from_numpy(kmeans.cluster_centers_).float().to(device)

    model = SingleIsoGPModel(
        inducing_points, n_coords=n_coords, p_atm=p_atm, mean=mean, nu = nu
    ).to(device)

    model.train()
    likelihood.train()

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(likelihood.parameters()), lr=lr
    )
    mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=train_y.size(0))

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


def _finite_land_subset(A_coords, values, land_mask):
    land_coords = A_coords[land_mask]
    land_vals   = values[land_mask]
    finite_mask = np.isfinite(land_vals)
    return land_coords[finite_mask], land_vals[finite_mask]


def save_3panel_map(A_coords, land_mask, extent,
                    mean_map, var_map, lik_map,
                    outpath, title_prefix="", true_coord=None):
    print( "running save_3panel_map with extent:", extent)

    plot_data = [
        _finite_land_subset(A_coords, mean_map, land_mask),
        _finite_land_subset(A_coords, var_map,  land_mask),
        _finite_land_subset(A_coords, lik_map,  land_mask),
    ]

    

    if all(len(coords) == 0 for coords, _ in plot_data):
        return

    fig, ax = plt.subplots(1, 1, figsize=(9, 7),
                            subplot_kw={"projection": ccrs.PlateCarree()})

    maps = [
        (lik_map,  f"{title_prefix} \n  Posterior Log-Likelihood",    "coolwarm"),
    ]


    for idx, (vals, title, cmap) in enumerate(maps):
        coords_land, vals_land = plot_data[idx]

        add_coast_and_borders(ax)
        ax.set_extent(extent, crs=ccrs.PlateCarree())

        if len(coords_land) < 3:
            ax.set_title(f"{title_prefix} {title}", fontsize=13, fontweight='bold')
            ax.text(0.5, 0.5, 'No finite data', transform=ax.transAxes,
                    ha='center', va='center', fontsize=12)
            continue

        triang = mtri.Triangulation(coords_land[:, 1], coords_land[:, 0])

        from sklearn.neighbors import KDTree as _KDTree
        land_kd   = _KDTree(coords_land[:, ::-1])
        tri_lons  = coords_land[triang.triangles, 1].mean(axis=1)
        tri_lats  = coords_land[triang.triangles, 0].mean(axis=1)
        centroids = np.column_stack([tri_lons, tri_lats])
        dists, _  = land_kd.query(centroids, k=1)
        grid_step = (extent[1] - extent[0]) / np.sqrt(len(A_coords))
        triang.set_mask(dists[:, 0] > grid_step * 0.75)

        vmin = np.nanpercentile(vals_land, 2)
        vmax = np.nanpercentile(vals_land, 98)
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax - vmin < 1e-10:
            vmin = np.nanmin(vals_land)
            vmax = np.nanmax(vals_land)
        if vmax - vmin < 1e-10:
            vmin -= 1e-6
            vmax += 1e-6

        levels = np.linspace(vmin, vmax, 50)
        tcf = ax.tricontourf(triang, vals_land, levels=levels, cmap=cmap,
                             transform=ccrs.PlateCarree(), extend='both')

        #if idx == 2 and true_coord is not None:
        ax.scatter(true_coord[1], true_coord[0],
                    c='black', s=80, marker='x', label='True location',
                    transform=ccrs.PlateCarree())
        ax.legend(loc='upper right', fontsize=15)

        cbar = plt.colorbar(tcf, shrink=.75, ax=ax, pad=0.02)
        cbar.ax.tick_params(labelsize=11)
        ax.set_title(f"{title}", fontsize=20)

        lon_min, lon_max, lat_min, lat_max = extent

        bar_km = 200
        mid_lat = (lat_min + lat_max) / 2
        bar_deg_lon = bar_km / (111.32 * np.cos(np.radians(mid_lat)))

        # Place safely inside the map
        x0 = lon_max - bar_deg_lon - 0.5
        y0 = lat_min + 0.25

        ax.plot(
            [x0, x0 + bar_deg_lon],
            [y0, y0],
            transform=ccrs.PlateCarree(),
            color="black",
            linewidth=3,
            solid_capstyle="butt",
            zorder=10
        )
        ax.text(
            x0 + bar_deg_lon / 2,
            y0 + 0.08,
            f"{bar_km} km",
            transform=ccrs.PlateCarree(),
            ha="center",
            va="bottom",
            fontsize=15,
            color="black",
            zorder=10
        )

    plt.subplots_adjust(top=0.999, bottom=0.0, left=0.05, right=0.99, hspace=0.0, wspace=0)
    print(f"Saving 3-panel map to {outpath}")
    plt.savefig(f"out1/map_backward/ALL_GRD/RF_GPR/{outpath}", dpi=300)
    plt.close()
     


def save_tricontour_on_land(A_coords, values, land_mask, extent, outpath,
                             cmap='viridis', levels=50, title=None):
    land_coords, land_vals = _finite_land_subset(A_coords, values, land_mask)

    if len(land_coords) < 3:
        fig = plt.figure(figsize=(10, 8))
        ax  = plt.axes(projection=ccrs.PlateCarree())
        add_coast_and_borders(ax)
        if extent:
            ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.set_title(title or 'No finite data')
        plt.tight_layout()
        plt.savefig(outpath, bbox_inches='tight', dpi=300)
        plt.close()
        return

    triang = mtri.Triangulation(land_coords[:, 1], land_coords[:, 0])

    from sklearn.neighbors import KDTree as _KDTree
    land_kd  = _KDTree(land_coords[:, ::-1])
    tri_lons = land_coords[triang.triangles, 1].mean(axis=1)
    tri_lats = land_coords[triang.triangles, 0].mean(axis=1)
    dists, _ = land_kd.query(np.column_stack([tri_lons, tri_lats]), k=1)
    grid_step = (extent[1] - extent[0]) / np.sqrt(len(A_coords))
    triang.set_mask(dists[:, 0] > grid_step * 0.75)

    vmin   = np.nanpercentile(land_vals, 2)
    vmax   = np.nanpercentile(land_vals, 98)
    levels = np.linspace(vmin, vmax, 50) if isinstance(levels, int) else levels

    fig = plt.figure(figsize=(10, 8))
    ax  = plt.axes(projection=ccrs.PlateCarree())
    add_coast_and_borders(ax)
    if extent:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    tcf = ax.tricontourf(triang, land_vals, levels=levels, cmap=cmap,
                         transform=ccrs.PlateCarree(), extend='both')
    plt.colorbar(tcf, ax=ax, label='Value')
    if title:
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(outpath, bbox_inches='tight', dpi=300)
    plt.close()


def _train_one_isotope(iso, samples_df, mean, use_environmental_vars,
                       n_iters, lr, verbose, env_columns, noise_init=1e-3,
                       per_type_params=None, available_env=None):
    
    nu = 1.5  # ← ADD THIS default here
    
    if per_type_params:
        ftype = ISO_TYPE_MAP.get(iso)
        if ftype and ftype in per_type_params:
            p          = per_type_params[ftype]
            n_iters    = p.get('n_iters',    n_iters)
            lr         = p.get('lr',         lr)
            noise_init = p.get('noise_init', noise_init)
            nu         = p.get('nu', 1.5) 
        
    try:
        df_iso = samples_df[~samples_df[iso].isna()].copy()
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
                U             = None
                X_full        = X_coords
                available_env = []   # [FIX-1] explicit empty list, not None
            else:
                U      = df_iso[available_env].values.astype(np.float32)
                X_full = np.hstack([X_coords, U])
        else:
            U             = None
            X_full        = X_coords
            available_env = []       # [FIX-1] explicit empty list, not None

        X_full_t = (torch.from_numpy(X_full.astype(np.float32))
                    .pin_memory().to(device, non_blocking=True))
        y_t      = (torch.from_numpy(y.astype(np.float32))
                    .pin_memory().to(device, non_blocking=True))

        if device.type == "cuda":
            torch.cuda.synchronize()

        model, lik, loss_hist = train_single_gp(
            X_full_t, y_t, mean,
            env_columns=iso_env_cols,
            n_iters=n_iters, lr=lr,
            n_coords=2,
            p_atm=U.shape[1] if U is not None else 0,
            verbose=verbose,
            noise_init=noise_init, nu = nu 
        )

        resid_for_test = np.array([])
        gp_noise_var   = 0.0
        p_normal       = 1.0
        p_studentt     = 1.0

        if model is not None and lik is not None:
            mu_train, _ = predict_gp_on_grid((model, lik), X_coords, U)
            raw_resid   = (y - mu_train.astype(np.float32))
            resid_for_test = raw_resid[~np.isnan(raw_resid)].astype(np.float64)

            if len(resid_for_test) >= 8:
                _, p_normal = normaltest(resid_for_test)
                df_val = lik.deg_free.item() if hasattr(lik, 'deg_free') else 4.0
                df_fit, loc_fit, scale_fit = t.fit(resid_for_test)
                resid_std = (resid_for_test - loc_fit) / scale_fit
                _, p_studentt = kstest(resid_std, lambda x: t.cdf(x, df=df_val))

            if hasattr(lik, 'noise'):
                gp_noise_var = float(lik.noise.item())

        if device.type == "cuda":
            torch.cuda.empty_cache()

        return iso, {
            'model':        model,
            'lik':          lik,
            'Xcoords':      X_coords,
            'env_columns':  available_env,   # always a list now
            'U':            U,
            'loss_history': loss_hist,
            'residuals':    resid_for_test,
            'residual_var': float(np.var(resid_for_test)) if len(resid_for_test) > 0 else 0.0,
            'gp_noise_var': gp_noise_var,
            'p_normal':     p_normal,
            'p_studentt':   p_studentt,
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
        print(f"[WARNING] [{iso}] Unexpected error {e}:")
        traceback.print_exc()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return iso, None


def train_per_isotope_gps_parallel(samples_df, isotopes, outfile, mean, env_columns,
                                   use_environmental_vars=False,
                                   n_iters=400, lr=0.05, verbose=False,
                                   n_jobs=-1, noise_init=1e-3, per_type_params=None):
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
            n_iters, lr, verbose, env_columns, noise_init,
            per_type_params=per_type_params
        )
        results[iso_key] = entry

        if verbose and device.type == "cuda":
            used  = torch.cuda.memory_allocated() / 1e6
            total = torch.cuda.get_device_properties(0).total_memory / 1e6
            print(f"  [{iso}] VRAM used: {used:.0f} / {total:.0f} MB")

    return results



def _to_pinned(arr: np.ndarray) -> torch.Tensor:
    """
    Convert a numpy array to a pinned (page-locked) CPU tensor for fast H2D transfer.
    Falls back to normal tensor if pinning fails (e.g. on CPU-only machines).
    """
    t = torch.from_numpy(arr.astype(np.float32))
    try:
        return t.pin_memory()
    except Exception:
        return t



@torch.inference_mode()
def predict_gp_on_grid(model_lik_tuple, A_coords, U_grid=None, batch_size=None):
    """
    Correct + fast prediction:
    - Uses latent GP (model(...)) not lik(model(...))
    - Adds Student-t noise variance ONCE (correctly)
    - Keeps everything consistent with downstream likelihood computation
    """

    model, lik = model_lik_tuple
    n_grid     = A_coords.shape[0]

    if model is None or lik is None:
        return (
            np.full(n_grid, np.nan, dtype=np.float32),
            np.full(n_grid, np.nan, dtype=np.float32)
        )

    # ── Build full input ─────────────────────────────────────────────
    X_full = A_coords if U_grid is None else np.hstack([A_coords, U_grid])

    if batch_size is None:
        batch_size = _adaptive_batch_size(X_full.shape[1])

    # Pinned memory (single allocation)
    X_pinned = _to_pinned(X_full)

    means = np.empty(n_grid, dtype=np.float32)
    vars_ = np.empty(n_grid, dtype=np.float32)

    # ── Precompute Student-t noise variance ─────────────────────────
    noise_var = lik.noise.item() if hasattr(lik, "noise") else 0.0

    if hasattr(lik, "deg_free"):
        df = lik.deg_free.item()
        if df > 2.0:
            # Student-t variance inflation: σ² * ν/(ν-2)
            noise_var = noise_var * (df / (df - 2.0))
        # else: variance undefined → leave as lower bound

    # ── Batched prediction ──────────────────────────────────────────
    for i in range(0, n_grid, batch_size):
        end   = min(i + batch_size, n_grid)
        X_bat = X_pinned[i:end].to(device, non_blocking=True)
        """
        # Safety check (important for debugging mismatches)
        expected_dim = model.variational_strategy.inducing_points.shape[1]
        actual_dim   = X_bat.shape[1]
        if expected_dim != actual_dim:
            raise RuntimeError(
                f"Input dimension mismatch: expected {expected_dim}, got {actual_dim}"
            )"""

        with gpytorch.settings.fast_pred_var(), \
             gpytorch.settings.cholesky_jitter(1e-3):

            f_pred = model(X_bat)

            mean_t = f_pred.mean
            var_t  = f_pred.variance + noise_var   

        means[i:end] = mean_t.detach().cpu().to(torch.float32).numpy()
        vars_[i:end] = var_t.detach().cpu().to(torch.float32).numpy()

    return means, vars_




def predict_all_isotopes_on_grid(trained_gps, A_coords, U_grid=None,
                                  env_columns=None, env_columns_flat=None,
                                  scalers=None, test_matchnames=None):
    iso_list   = list(trained_gps.keys())
    n_grid     = A_coords.shape[0]
    col_to_idx = (
        {col: i for i, col in enumerate(env_columns_flat)}
        if U_grid is not None and env_columns_flat else {}
    )

    means = np.zeros((n_grid, len(iso_list)), dtype=np.float32)
    vars_ = np.zeros((n_grid, len(iso_list)), dtype=np.float32)

    for j, iso in enumerate(tqdm(iso_list, desc="Predicting on grid", unit="isotope")):
        entry = trained_gps.get(iso)
        if entry is None:
            means[:, j] = np.nan
            vars_[:, j] = np.nan
            continue

        model = entry.get('model')
        lik   = entry.get('lik')
        U_iso = None

        if U_grid is not None and env_columns is not None:
            iso_cols = (env_columns.get(iso, []) if isinstance(env_columns, dict)
                        else env_columns)
            if iso_cols and col_to_idx:
                idxs = [col_to_idx[c] for c in iso_cols if c in col_to_idx]
                if idxs:
                    U_iso = U_grid[:, idxs]
        if model is not None and lik is not None:
            """

            iso_env_cols = (env_columns.get(iso, [])
                            if isinstance(env_columns, dict)
                            else env_columns_flat)
            torch.save(
                {
                    "model":           model.state_dict(),
                    "lik":             lik.state_dict(),
                    "env_columns":     iso_env_cols,
                    "scalers":         scalers if scalers is not None else {},
                    "test_matchnames": list(test_matchnames) if test_matchnames is not None else [],
                },
                f"models/gpr/{'envT' if env_columns is not None else 'envF'}/{iso}_model.pt"
            )"""

            mu, var = predict_gp_on_grid((model, lik), A_coords, U_iso)
            means[:, j] = mu
            vars_[:, j] = var

        if device.type == "cuda":
            torch.cuda.empty_cache()

    return means, vars_, iso_list


def compute_posterior(log_liks: np.ndarray,
                      land_mask: np.ndarray,
                      prior: np.ndarray) -> np.ndarray:
    from scipy.special import logsumexp

    log_liks = np.where(np.isfinite(log_liks), log_liks, 0.0)
    log_lik             = log_liks.sum(axis=1)          # (n_grid,)
    log_lik[~land_mask] = -np.inf                        # zero out ocean
    log_prior = np.log(np.maximum(prior, 1e-300))
    log_post  = log_lik + log_prior                      # (n_grid,)
    finite_mask = np.isfinite(log_post)
    if not finite_mask.any():
        return np.where(land_mask, 1.0 / land_mask.sum(), 0.0)

    log_post -= logsumexp(log_post[finite_mask])         
    posterior = np.where(finite_mask, np.exp(log_post), 0.0)

    s = posterior.sum()
    if s > 0:
        return posterior / s
    else:
        return np.where(land_mask, 1.0 / land_mask.sum(), 0.0)
    


def _adaptive_batch_size(n_features: int, base: int = 4000) -> int:
    """
    Return a batch size that uses ~60 % of free VRAM (GPU) or stays at base (CPU).
    Prevents OOM on large grids while keeping transfers efficient.
    """
    if not torch.cuda.is_available():
        return base
    try:
        free, total = torch.cuda.mem_get_info()
        bytes_per_pt = (n_features + 2) * 4
        safe_pts     = int(free * 0.60 / bytes_per_pt)
        return max(512, min(safe_pts, 32_000))
    except Exception:
        return base



def compute_likelihood_maps_for_sample(means, vars_, y_obs,
                                        trained_gps=None, iso_list=None):

    n_grid, m = means.shape
    log_liks  = np.zeros((n_grid, m), dtype=np.float64)


    for j in range(m):
 
        if np.isnan(y_obs[j]):
            raise ValueError(f"NaN isotope detected: j={j}, iso={iso_list[j]}, y_obs={y_obs}")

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

def run_gpr_pipeline(samples_df, isotopes, env_df, env_columns, test_samples_df, outfile,
                     use_environmental_vars=USE_ENV_VAR,
                     grid_resolution=GRID_RESOLUTION, n_iters=GPR_N_ITERS,
                     completeness_required=COMPLETENESS_REQUIRED, lr=GPR_LR,
                     plot_isoscapes_flag=PLOT_ISOSCAPES, bbox=BBOX,
                     prior_type=PRIOR_TYPE, verbose=VERBOSE, mean=GPR_MEAN,
                     plot_hpd=PLOT_HPD, noise_init=GPR_NOISE_INIT,
                     kde_distr=KDE_DISTR, correlation_threshold=CORRELATION_THRESHOLD,
                     per_type_params=PER_TYPE_PARAMS, scalers=None, regression=REGRESSION, fold = None):

    test_samples_names = test_samples_df["matchname"].str.strip().tolist()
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

    trained_gps = train_per_isotope_gps_parallel(
        samples_df, isotopes, outfile, mean,
        env_columns,
        use_environmental_vars=use_environmental_vars,
        n_iters=n_iters, lr=lr,
        verbose=verbose,
        n_jobs=os.cpu_count(),
        noise_init=noise_init,
        per_type_params=per_type_params
    )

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
            noise_init             = noise_init,
            per_type_params        = per_type_params,
            # [FIX-2] trained_gps no longer passed here
            scalers                = scalers
        )

    if DROP_CORRELATION:
        isotopes = drop_correlated_features(
            trained_gps, isotopes, samples_df,
            threshold=correlation_threshold,
            verbose=verbose, per_type_params=per_type_params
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
                print(f"  [{iso}] Shapiro-Wilk p={p_norm:.4f}{flag_norm} "
                      f"| Student-t KS p={p_t:.4f}{flag_t}")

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

            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].hist(res, bins=20, edgecolor='k', alpha=0.7)
            axes[0].grid(True)
            axes[0].set_title(f'{iso} residuals histogram')

            n         = len(res)
            quantiles = np.arange(1, n + 1) / (n + 1)

            if p_normal >= NORMALITY_ALPHA:
                dist      = stats.norm
                sparams   = ()
                title_str = f'{iso} Q-Q (Gaussian)'
            else:
                dist      = stats.t
                sparams   = (df,)
                title_str = f'{iso} Q-Q (Student-t, df={df:.2f})'

            theoretical_q = dist.ppf(quantiles, *sparams)
            sample_q      = np.sort(res)
            q25, q75      = np.percentile(sample_q, [25, 75])
            t25, t75      = dist.ppf([0.25, 0.75], *sparams)
            slope         = (q75 - q25) / (t75 - t25)
            intercept     = q25 - slope * t25
            fit_line      = slope * theoretical_q + intercept
            se = (slope / stats.norm.pdf(theoretical_q)) * np.sqrt(
                quantiles * (1 - quantiles) / n)
            upper = fit_line + 1.96 * se
            lower = fit_line - 1.96 * se

            axes[1].plot(theoretical_q, sample_q, 'o', ms=3, color='steelblue', alpha=0.6)
            axes[1].plot(theoretical_q, fit_line, 'k-', linewidth=1, label='Reference line')
            axes[1].fill_between(theoretical_q, lower, upper,
                                 alpha=0.2, color='red', label='95% CI')
            axes[1].set_xlabel('Theoretical quantiles')
            axes[1].set_ylabel('Sample quantiles')
            axes[1].set_title(title_str)
            axes[1].legend(fontsize=7)
            axes[1].grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f'figures/normal_distr/{iso}_residual_diagnostics.png', dpi=150)
            plt.close()

        print("\n=== Learned df per isotope ===")
        for iso, entry in trained_gps.items():
            if entry and entry.get('lik'):
                print(f"{iso}: df = {entry['lik'].deg_free.item():.3f}")

    means, vars_, iso_list = predict_all_isotopes_on_grid(
        trained_gps, A_coords, U_grid,
        env_columns=env_columns,
        env_columns_flat=env_columns_flat,
        scalers=scalers,
        test_matchnames=test_samples_names
    )

    prior  = np.where(land_mask, 1.0, 0.0)
    prior /= prior.sum()

    results = {}
    for idx, row in test_samples_df.reset_index(drop=True).iterrows():
        sample_name = f"sample_{idx}"
        y_obs       = np.array([row.get(iso, np.nan) for iso in iso_list], dtype=np.float64)
        test_lat    = row['Latitude']
        test_lon    = row['Longitude']
        sample_name = row['matchname'] 

        if np.all(np.isnan(y_obs)):
            #log_drop(sample_name, "All isotope values are missing (y_obs is all NaN)")
            results[sample_name] = {'distance_km': np.nan}
            continue

        if verbose:
            print(f"\nProcessing {sample_name}: lat={test_lat}, lon={test_lon}")

        # [FIX-5/6] compute_likelihood_maps now returns LOG-likelihoods
        log_liks = compute_likelihood_maps_for_sample(
            means, vars_, y_obs,
            trained_gps=trained_gps,
            iso_list=iso_list
        )
        if np.all(~np.isfinite(log_liks)):
            #log_drop(sample_name, "All likelihoods are non-finite (NaN/Inf)")
            results[sample_name] = {'distance_km': np.nan}
            continue

        iso_outputs = {}
        for j, iso in enumerate(iso_list):
            if plot_isoscapes_flag and sample_name in ["03LO69"]:
                print(f"Plotting isoscapes for {sample_name} - {iso}")
                mean_map = means[:, j]
                var_map  = vars_[:, j]

                lik_land = np.where(land_mask, np.exp(log_liks[:, j]), 0.0)
                lik_land = lik_land / (lik_land.sum() + 1e-12)

                out_3panel = f"{sample_name}_{iso}_pred"
                os.makedirs(f"{outfile}/combined_maps", exist_ok=True)

                save_3panel_map(
                    A_coords, land_mask, extent,
                    mean_map, var_map, lik_land,
                    out_3panel,
                    title_prefix=f"Sample {sample_name} - Feature {iso}",
                    true_coord=(test_lat, test_lon)
                )

       
        posterior = compute_posterior(log_liks, land_mask, prior)

        if np.all(~np.isfinite(posterior) | (posterior == 0)):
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
        if not np.isfinite(mode_idx):
            results[sample_name] = {'distance_km': np.nan}
            continue

        

        is_valid = np.isfinite(distance_haversine)

        results[sample_name] = {
            'y_obs':       y_obs,
            'mode_coord':  mode_coord,
            'distance_km': distance_haversine,
            'posterior':   posterior,
            'per_isotope': iso_outputs,
            "real_lat":    test_lat,
            "real_lon":    test_lon,
            "pred_lat":    mode_coord[0],
            "pred_lon":    mode_coord[1],
            "sample_name": test_samples_df.loc[idx, 'matchname'] if 'matchname' in test_samples_df.columns else None
        }

        """
        save_log = True  
        if save_log:
            path = f"log_maps/{'GPR_ENVT' if use_environmental_vars else 'GPR_ENVF'}/{'RND' if TEST_METHOD == 'KF_RND' else 'GRD' }/{fold}"
            print(path)
            if os.path.exists("log_maps"):
                os.makedirs(path, exist_ok=True)
            np.savez_compressed(f"{path}/{sample_name}.npz",
                log_L = log_liks.sum(axis=1).astype(np.float32),  # (n_grid,)
                coords = A_coords.astype(np.float32),             # (n_grid, 2)
                true_coord = np.array([test_lat, test_lon], dtype=np.float32),
                land_mask = land_mask.astype(np.bool_),
                sample_name = sample_name
            )"""

    return results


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

