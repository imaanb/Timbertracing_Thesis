from importlib.resources import path
import os
import pickle
import itertools
from tabnanny import verbose
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
from sklearn.preprocessing import PowerTransformer
import torch

from Timbertracing_Thesis.studentt_gpr import run_gpr_pipeline # studentt_gpr import  run_gpr_pipeline #
from snllius.EBKRPModel import run_kriging_pipeline
#from kriging import run_kriging_pipeline
from Timbertracing_Thesis.rf_studentt import run_RF_gpr_pipeline
from Timbertracing_Thesis.config import (
    ISO_TYPE_MAP, LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, GRID_RESOLUTION, DATA_PATH,  
    ENV_VARS, FEATURES_DICT, FEATURE_TYPES, PER_TYPE_PARAMS, TEST_METHOD, OUTPUT_FILE, 
    GPR_N_ITERS, GPR_LR, PLOT_ISOSCAPES, PRIOR_TYPE, USE_ENV_VAR, VERBOSE, COMPLETENESS_REQUIRED,
    GPR_MEAN, GEO_DICT, CARDINAL_SITE_CLUSTERS, PLOT_HPD, MAIN_METHOD, VARIOGRAM_MODEL, PCA_ENABLED, REGRESSION, N_COMPONENTS, SPEARMAN_THRESHOLD,  KRIGING_METHOD, get_site_name, GPR_NOISE_INIT, 
    GRID_PATH , KDE_DISTR, CORRELATION_THRESHOLD
)
from snllius.random_assign import run_random_pipeline
from sklearn.preprocessing import StandardScaler 
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from scipy.stats import yeojohnson 

from scipy.special import logit 

from scipy.stats import shapiro
from scipy.stats import boxcox, yeojohnson


import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer
from scipy.special import logit, expit

torch.manual_seed(42)
np.random.seed(42)

import random 

def set_all_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_all_seeds(42)  # Call this before selecting test samples




class IsotopeTransformer:
    def __init__(self, genetic_features=None):
        self.genetic_features = set(genetic_features) if genetic_features else set()
        self.transformers = {}
        self.methods     = {} # ← add this

    # ── fit + transform ─────────────────────────────────────────────
    def fit_transform(self, df, features):
        df = df.copy()

        for feat in features:
            col = df[feat].dropna()

            if len(col) < 3:
                self.methods[feat] = 'none'
                continue

            if feat in self.genetic_features:
                # SNP values 0/1/2 — center at 0, symmetric, no logit
                df.loc[col.index, feat] = col - 1.0
                self.methods[feat] = 'snp_center'

            else:
                # check if already normal — skip YJ if so
                _, p_sw = shapiro(col.values[:min(len(col), 5000)])

                if p_sw >= 0.05:
                    # already normal — just record, z-score handles the rest
                    self.methods[feat] = 'none'
                    continue

                # clip outliers before fitting to protect lambda estimate
                lo = col.quantile(0.01)
                hi = col.quantile(0.99)
                col_clipped = col.clip(lo, hi)

                pt = PowerTransformer(method='yeo-johnson', standardize=False)
                pt.fit(col_clipped.values.reshape(-1, 1))

                # transform unclipped original values
                transformed = pt.transform(col.values.reshape(-1, 1)).ravel()
                df.loc[col.index, feat] = transformed
                self.transformers[feat] = pt
                self.methods[feat] = 'yeojohnson'

        return df
    

    # ── transform ───────────────────────────────────────────────────
    def transform(self, df, features):
        df = df.copy()

        for feat in features:
            col = df[feat].dropna()
            if len(col) == 0:
                continue

            method = self.methods.get(feat, 'none')

            if method == 'snp_center':
                df.loc[col.index, feat] = col - 1.0

            elif method == 'yeojohnson':
                pt = self.transformers[feat]
                transformed = pt.transform(col.values.reshape(-1, 1)).ravel()
                df.loc[col.index, feat] = transformed

            # method == 'none' → leave as-is, z-score in standardizer handles it

        return df


    # ── inverse transform ───────────────────────────────────────────
    def inverse_transform(self, feat, values):
        method = self.methods.get(feat, 'none')

        if method == 'snp_center':
            return values + 1.0

        elif method == 'yeojohnson':
            pt = self.transformers[feat]
            values = np.asarray(values).reshape(-1, 1)
            return pt.inverse_transform(values).ravel()

        return values

class ProvenanceRunner:
    
    
# ── 1. __init__ ─────────────────────────────────────────────────────────────
    
    def __init__(self, n_iters_override=None, lr_override=None, feature_types_override=None, 
                 
                 use_env_var_override=None, variogram_model_override=None, test_method_override=None, 
                 run_name=None, main_method_override=None, pca_override=None, n_components_override=None, 
                 prior_type_override=None, kriging_method_override=None, env_vars_override=None, 
                 path_override=None, noise_init_override=None, mean_override=None, completeness_required_override=None,
                   plot_hpd_override=None, verbose_override=None, plot_isoscapes_flag_override=None, spearman_threshold_override=None,
                    correlation_threshold_override=None, grid_path_override=None, kde_distr_override=None, per_type_params_override=None, regression_override=None, **kwargs):
        
        self.BBOX = (LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)
        
        # Use override or default value
        def _get_override(override, default):
            return override if override is not None else default
        
        self.run_name = _get_override(run_name, OUTPUT_FILE)
        self.feature_types = _get_override(feature_types_override, FEATURE_TYPES)
        self.variogram_model = _get_override(variogram_model_override, VARIOGRAM_MODEL)
        self.main_method = _get_override(main_method_override, MAIN_METHOD)
        self.test_method = _get_override(test_method_override, TEST_METHOD)
        self.pca_TF = _get_override(pca_override, PCA_ENABLED)
        self.n_components = _get_override(n_components_override, N_COMPONENTS)
        self.prior_type = _get_override(prior_type_override, PRIOR_TYPE)
        self.kriging_method = _get_override(kriging_method_override, KRIGING_METHOD)
        self.n_iters = _get_override(n_iters_override, GPR_N_ITERS)
        self.lr = _get_override(lr_override, GPR_LR)
        self.env_columns = _get_override(env_vars_override, ENV_VARS)
        self.noise_init = _get_override(noise_init_override, GPR_NOISE_INIT)
        self.completeness_required = _get_override(completeness_required_override, COMPLETENESS_REQUIRED)
        self.spearman_threshold = _get_override(spearman_threshold_override, SPEARMAN_THRESHOLD)

        
        # Load data
        self.features = self._extract_features()
        self.samples = self._load_samples(str(_get_override(path_override, DATA_PATH)), self.features)
        self.env_df = self._load_env(str(_get_override(grid_path_override, GRID_PATH)))
        self.use_env_var = _get_override(use_env_var_override, USE_ENV_VAR)
        
        self.test_candidates = self._filter_candidates()

        self.mean = _get_override(mean_override, GPR_MEAN)
        self.plot_hpd = _get_override(plot_hpd_override, PLOT_HPD)
        self.verbose = _get_override(verbose_override, VERBOSE)
        self.plot_isoscapes_flag = _get_override(plot_isoscapes_flag_override, PLOT_ISOSCAPES)
        self.kde_distr = _get_override(kde_distr_override, KDE_DISTR)
        self.correlation_threshold = _get_override(correlation_threshold_override, CORRELATION_THRESHOLD)
        self.per_type_params = _get_override(per_type_params_override, PER_TYPE_PARAMS)

        self.regression = _get_override(regression_override, REGRESSION)

    
    # ── 2. filter_env_by_spearman_per_feature  (NEW METHOD) ─────────────────────
    def filter_env_by_spearman_per_feature(self, df, features, env_vars_list):
        """
        For each feature (isotope), keep only env vars with |Spearman r| >= threshold.
        Returns dict: {feature -> [relevant env var col names]}
        Fitted on df (should always be train_samples only).
        """
        feature_env_map = {}
        for feature in features:
            kept = []
            
            # Use the threshold passed by Optuna (or the config default if not in HPO)
            threshold = self.spearman_threshold
            
            for env_var in env_vars_list:
                valid = df[[feature, env_var]].dropna()
                
                if len(valid) < 5:
                    continue
                r, _ = spearmanr(valid[feature], valid[env_var])

                # Skip invalid correlations
                if r is None or np.isnan(r):
                    continue

                # Optional: also guard against weird types
                try:
                    if abs(float(r)) >= threshold:
                        kept.append(env_var)
                except Exception:
                    continue

            feature_env_map[feature] = kept
        return feature_env_map
    

 
    # ------------------------------------------------------------------
    # LOADING + CLEANUP
    # ------------------------------------------------------------------
    def contamination_checker(self, train_samples_df, test_samples_df):
        # Check for overlap in 'matchname' between train and test sets
        train_names = set(train_samples_df['matchname'])
        test_names = set(test_samples_df['matchname'])
        overlap = train_names.intersection(test_names)
        if overlap:
            print(f"Warning: {len(overlap)} overlapping matchname(s) found between train and test sets: {overlap}")
        else:
            #print("No contamination: train and test sets are disjoint on 'matchname'.")
            pass 

    def get_feature_type(self, feature):
        return ISO_TYPE_MAP.get(feature, "isotope")
    

    def find_test_candidates(self, completeness_required, features, samples_df):
        feature_mask = (
            samples_df[features].notna().mean(axis=1)
            >= (completeness_required / 100)
        )
        return samples_df[feature_mask].reset_index(drop=True)


    # ── 3. standardizer ─────────────────────────────────────────────────────────
    def standardizer(self, train_samples, test_samples, spearman_threshold=SPEARMAN_THRESHOLD, features_override=None):
        """
        Standardizes features and env vars.
        When use_env_var is set:
        - Runs per-feature Spearman filtering
        - Optionally applies per-feature PCA on the filtered env vars
        Returns: train_samples, test_samples, fold_env_df, env_cols_out, scalers
        env_cols_out is dict {feature -> [col_names]} or None
        """
        
      
        features = features_override if features_override is not None else self.features
        train_samples = train_samples.copy(deep=True)
        test_samples  = test_samples.copy(deep=True)
        scalers = {}
        

        

        # ── apply per-type normalising transform (fit on train only) ─────────────
        self.iso_transformer = IsotopeTransformer(genetic_features=FEATURES_DICT.get('genetic', []))
        train_samples = self.iso_transformer.fit_transform(train_samples, features)
        test_samples  = self.iso_transformer.transform(test_samples, features)


        for col in features:
            if train_samples[col].isna().all():
                print(f"  WARNING: {col} has all NaN in training!")
                continue

            scaler = StandardScaler()
            train_notna = ~train_samples[col].isna()
            scaler.fit(train_samples.loc[train_notna, [col]])

            if train_notna.any():
                train_samples.loc[train_notna, col] = scaler.transform(
                    train_samples.loc[train_notna, [col]]
                ).ravel()

            test_notna = ~test_samples[col].isna()
            if test_notna.any():
                test_samples.loc[test_notna, col] = scaler.transform(
                    test_samples.loc[test_notna, [col]]
                ).ravel()

            scalers[f"{col}_isotope"]  = self.iso_transformer
            scalers[f"{col}_standard"] = scaler



        # 2. Env vars
        fold_env_df = None
        if self.use_env_var:
            fold_env_df = self.env_df.copy(deep=True)

            for col in self.env_columns:
                scaler = StandardScaler()
                train_filled = train_samples[col].fillna(train_samples[col].mean()).values.reshape(-1, 1)
                scaler.fit(train_filled)

                train_notna = ~train_samples[col].isna()
                if train_notna.any():
                    train_samples.loc[train_notna, col] = scaler.transform(
                        train_samples.loc[train_notna, [col]]
                    ).ravel()

                fold_env_df[col] = scaler.transform(fold_env_df[[col]]).ravel()

                # ── ADD: standardize test env vars with the SAME scaler ──────────
                test_notna = ~test_samples[col].isna()
                if test_notna.any():
                    test_samples.loc[test_notna, col] = scaler.transform(
                        test_samples.loc[test_notna, [col]]
                    ).ravel()
                # ── END ADD ───────────────────────────────────────────────────────

                #scalers[f"{col}_standard"] = scaler           # ← was scalers[col]
                #scalers[f"{col}_isotope"]  = self.iso_transformer


            # ── Spearman filtering per feature ──────────────────────────────
            filtered_env_vars_map = self.filter_env_by_spearman_per_feature(
                train_samples,
                features,
                self.env_columns,
                
            )
           

            if self.pca_TF:
                pca_cols_per_feature = {}
                train_samples_pca    = train_samples.copy()
                test_samples_pca     = test_samples.copy()          # ← ADD THIS

                non_env_cols     = [c for c in fold_env_df.columns if c not in self.env_columns]
                fold_env_df_pca  = fold_env_df[non_env_cols].copy()

                for feature, kept_env_vars in filtered_env_vars_map.items():
                    n_kept = len(kept_env_vars)

                    if n_kept == 0:
                        pca_cols_per_feature[feature] = []
                        continue

                    if n_kept < 3:
                        pca_cols_per_feature[feature] = kept_env_vars
                        for col in kept_env_vars:
                            if col not in fold_env_df_pca.columns:
                                fold_env_df_pca[col] = fold_env_df[col].values
                            if col not in train_samples_pca.columns:
                                train_samples_pca[col] = train_samples[col]
                            # ── also copy raw col into test ──────────────────────────
                            if col not in test_samples_pca.columns:
                                test_samples_pca[col] = test_samples[col]  # ← ADD
                        continue

                    feature_env_df = fold_env_df[kept_env_vars].copy()
                    feature_env_df_transformed, train_transformed, pca_obj, pc_cols = \
                        self.apply_pca_to_env(feature_env_df, train_samples, kept_env_vars)

                    os.makedirs(f"models/{self.main_method}", exist_ok=True)
                    with open(f"models/{self.main_method}/{feature}_pca.pkl", "wb") as f:
                        pickle.dump({'pca': pca_obj, 'raw_cols': kept_env_vars}, f)

                    safe_name    = feature.replace(" ", "_").replace("/", "_")
                    renamed_pcs  = {pc: f"{safe_name}__{pc}" for pc in pc_cols}
                    namespaced_pcs = list(renamed_pcs.values())

                    # ── env grid ────────────────────────────────────────────────────
                    for orig, new in renamed_pcs.items():
                        fold_env_df_pca[new] = feature_env_df_transformed[orig].values

                    # ── train samples ───────────────────────────────────────────────
                    for orig, new in renamed_pcs.items():
                        train_samples_pca[new] = train_transformed[orig].values

                    # ── test samples — transform with the SAME fitted pca_obj ───────  ← ADD BLOCK
                    test_env_cols_present = [c for c in kept_env_vars if c in test_samples_pca.columns]
                    if test_env_cols_present:
                        # Fill missing env cols with train column means (safest fallback)
                        train_col_means = train_samples[kept_env_vars].mean()
                        test_env_data = (
                            test_samples_pca[kept_env_vars]
                            .reindex(columns=kept_env_vars)          # ensure correct order
                            .fillna(train_col_means)
                            .values
                        )
                        test_pca_result = pca_obj.transform(test_env_data)
                        test_pc_df = pd.DataFrame(
                            test_pca_result, columns=pc_cols, index=test_samples_pca.index
                        )
                        for orig, new in renamed_pcs.items():
                            test_samples_pca[new] = test_pc_df[orig].values
                    # ── END ADD BLOCK ────────────────────────────────────────────────

                    pca_cols_per_feature[feature] = namespaced_pcs

                return train_samples_pca, test_samples_pca, fold_env_df_pca, pca_cols_per_feature, scalers
    #                          ^^^^^^^^^^^^^^^^ was bare `test_samples`

            else:
                # No PCA — return per-feature filtered map as env_cols_out
                return train_samples, test_samples, fold_env_df, filtered_env_vars_map, scalers
        
        return train_samples, test_samples, fold_env_df, None, scalers
    
    
    def apply_pca_to_env(self, fold_env_df, train_samples, env_vars):
        """
        Applies PCA to environmental variables.
        Fits PCA on the environmental grid (fold_env_df) to capture the main modes 
        of environmental variation across the landscape.
        Then transforms both the grid and the training samples.
        """
        # Use PCA to reduce dimensionality while keeping 99% of variance
        pca = PCA(n_components=self.n_components )
        
        # Extract environmental data from grid and train samples
        # Ensure we only select the environmental columns for PCA
        grid_env_data = fold_env_df[env_vars]
        train_env_data = train_samples[env_vars]

        # Fill missing values with column means
        grid_env_data = fold_env_df[env_vars].fillna(fold_env_df[env_vars].mean())
        train_env_data = train_samples[env_vars].fillna(train_samples[env_vars].mean())
        
        # Fit PCA on the training environment to capture 
        pca.fit(train_env_data) 
        
        # Transform both grid and training samples
        grid_pca_result = pca.transform(grid_env_data)
        train_pca_result = pca.transform(train_env_data)
        
        # Create new column names for PCs
        n_pcs = pca.n_components_
        pc_cols = [f"PC{i+1}" for i in range(n_pcs)]
        
        # --- Update Grid DataFrame ---
        # Create a DataFrame for PCs with the same index as original
        grid_pc_df = pd.DataFrame(grid_pca_result, columns=pc_cols, index=fold_env_df.index)
        # Drop original env vars and concatenate PCs - preserving other cols (Lat/Lon)
        fold_env_df_new = pd.concat([fold_env_df.drop(columns=env_vars), grid_pc_df], axis=1)
        
        # --- Update Training DataFrame ---
        train_pc_df = pd.DataFrame(train_pca_result, columns=pc_cols, index=train_samples.index)
        # Drop original env vars and concatenate PCs - preserving other cols
        train_samples_new = pd.concat([train_samples.drop(columns=env_vars), train_pc_df], axis=1)
        
        return fold_env_df_new, train_samples_new, pca, pc_cols
    





    def _load_samples(self, path, features):
        samples = pd.read_csv(path)
        samples.columns = samples.columns.str.strip()
        samples = samples.replace("NA", np.nan)
        for col in features:
            samples[col] = samples[col].astype(str).str.strip()
            samples[col] = pd.to_numeric(samples[col], errors='coerce')
        for col in self.env_columns:
            samples[col] = samples[col].astype(str).str.strip()
            samples[col] = pd.to_numeric(samples[col], errors='coerce')

        # Strip whitespace from matchname column
        samples['matchname'] = samples['matchname'].astype(str).str.strip()
        # Remove columns with no unique entries (constant columns)
        # Remove constant columns while preserving matchname and features
        cols_to_keep = set(['matchname'] + self.features)
        
        # Remove duplicate columns
        samples = samples.loc[:, ~samples.columns.duplicated(keep='first')]

        return samples

    def _load_env(self, grid_path):
        env_df = pd.read_csv(grid_path)
        env_df.columns = env_df.columns.str.strip()
        return env_df
    
    def drop_uniform_and_constant_columns(self, train_samples, test_samples, features=None):
        if features is None:
            features = self.features
            
        nunique = train_samples[features].nunique()
        uniform_cols = nunique[nunique <= 1].index.tolist()

        train_samples = train_samples.drop(columns=uniform_cols)
        test_samples  = test_samples.drop(columns=uniform_cols)

        remaining_features = [f for f in features if f not in uniform_cols]

        # Handle duplicates
        duplicated_cols = train_samples[remaining_features].T.duplicated(keep='first')
        duplicate_cols_to_drop = list(np.array(remaining_features)[duplicated_cols])

        train_samples = train_samples.drop(columns=duplicate_cols_to_drop)
        test_samples  = test_samples.drop(columns=duplicate_cols_to_drop)

        remaining_features = [
            f for f in remaining_features if f not in duplicate_cols_to_drop
        ]

        # Collect all removed columns
        removed_columns = uniform_cols + duplicate_cols_to_drop
        if removed_columns:
            print(f"Removed columns due to uniformity or duplication: {removed_columns}")
        else:
            print("No uniform or duplicate columns found.")
        
        return train_samples, test_samples, remaining_features


    def _extract_features(self):
        flat = []
        for ft in self.feature_types:
            items = FEATURES_DICT[ft]
            if isinstance(items, list):
                flat.extend(items)
            else:
                flat.append(items)
        return flat

    def _filter_candidates(self):
        feature_mask = (
            self.samples[self.features].notna().mean(axis=1)
            >= (self.completeness_required / 100)
        )
        return self.samples[feature_mask].reset_index(drop=True)


    def get_valid_test_sites(self, sites):
        valid_sites = []
        for site in sites:
            site_tree_ids = set(GEO_DICT[site])
            site_samples = self.test_candidates[self.test_candidates["matchname"].isin(site_tree_ids)]
            
            # Check if any samples from this site have valid feature values
            if not site_samples.empty and not site_samples[self.features].dropna().empty:
                valid_sites.append(site)
            else:
                print(f"Skipping site {site}: no trees with valid feature values")
        return valid_sites
    
  
    
        
    

    # ------------------------------------------------------------------
    # MAIN EXECUTION LOGIC
    # ------------------------------------------------------------------

    def run(self, return_result  = True):
        """Entry point — calls the correct evaluation method."""

        if self.test_method == "random":
            result = self.run_random_test(return_result = return_result)
        elif self.test_method == "KF_RND":
            result = self.run_kfold_random(return_result = return_result)
        elif self.test_method == "KF_GRD":
            result = self.run_random_kfold_geographic(return_result=return_result)
        elif self.test_method == "KF_GCN" or self.test_method == "KF_GCE" or self.test_method == "KF_GCS" or self.test_method == "KF_GCW": 
            result = self.run_geographic_cv(return_result = return_result)
        elif self.test_method == "single_site":
            result = self.run_single_site(return_result=return_result)
        else:
            raise ValueError(f"Unknown test method: {self.test_method}")

        if return_result:
            return result
    # ------------------------------------------------------------------
    # RANDOM 5-SAMPLE DIAGNOSTIC
    # ------------------------------------------------------------------

    # ── 5. run_random_test ───────────────────────────────────────────────────────
    def run_random_test(self, return_result=True):
        np.random.seed(42)  # for reproducibility of random sampling
        #test_samples = self.test_candidates.iloc[
        #    np.random.choice(len(self.test_candidates), 1, replace=False)
        #].reset_index(drop=False)
        
        test_samples = self.test_candidates[
            self.test_candidates['matchname'].isin(["18LO01"])
        ].reset_index(drop=False)


        train_samples = self.samples[
            ~self.samples['matchname'].isin(test_samples['matchname'])
        ]

        self.contamination_checker(train_samples, test_samples)

        # 1. drop first
        train_samples, test_samples, current_features = self.drop_uniform_and_constant_columns(
            train_samples, test_samples, self.features
        )

        # 2. standardize on cleaned data with updated feature list
        train_samples_st, test_samples_st, env_df_st, env_cols_out, scalers = self.standardizer(
            train_samples, test_samples, spearman_threshold=self.spearman_threshold,
            features_override=current_features
        )
        
        env_columns_current = env_cols_out if env_cols_out is not None else self.env_columns

        print(test_samples["matchname"].values[0])
        print(self.spearman_threshold, "spearman threshold used for filtering env vars")
        if self.main_method == "GPR":
            results = run_gpr_pipeline(
                train_samples_st, current_features, env_df_st, env_columns_current, test_samples_st,
                outfile=f"{OUTPUT_FILE}",
                use_environmental_vars=self.use_env_var,
                grid_resolution=GRID_RESOLUTION,
                n_iters=self.n_iters,
                lr=self.lr,
                completeness_required=self.completeness_required,
                plot_isoscapes_flag=self.plot_isoscapes_flag,
                plot_hpd=self.plot_hpd,
                bbox=self.BBOX,
                prior_type=self.prior_type,
                verbose=self.verbose,
                mean=self.mean,
                noise_init=self.noise_init, kde_distr = self.kde_distr, correlation_threshold=self.correlation_threshold,
                per_type_params=self.per_type_params, 
                scalers=scalers, regression = self.regression)   
            

        elif self.main_method == "random":
            results = run_random_pipeline(test_samples)
        elif self.main_method == "RF_GPR":
            results = run_RF_gpr_pipeline(
                train_samples_st, current_features, env_df_st, env_columns_current, test_samples_st,
                outfile=f"{OUTPUT_FILE}/random_rf_gpr",
                use_environmental_vars=self.use_env_var,
                grid_resolution=GRID_RESOLUTION,
                n_iters=self.n_iters, lr=self.lr,
                completeness_required=self.completeness_required,
                plot_isoscapes_flag=self.plot_isoscapes_flag,
                bbox=self.BBOX, prior_type=self.prior_type,
                verbose=self.verbose, mean=None, correlation_threshold=self.correlation_threshold, 
                per_type_params=self.per_type_params, regression=self.regression, scalers=scalers
            )
        else:
            print(f"Method {self.main_method} does not exist")

        site_distances = {}
        for sample_id, data in results.items():
            if 'sample_name' in data:
                matchname = data['sample_name']
                site_num  = get_site_name(matchname)
                distance  = data['distance_km']
                site_distances.setdefault(site_num, []).append(distance)

        if site_distances:
            print(f"\n=== Average distance per site ===")
            for site in sorted(site_distances.keys()):
                avg_dist  = np.mean(site_distances[site])
                n_samples = len(site_distances[site])
                print(f"Site {site}: avg distance is {avg_dist:.2f} km (n={n_samples} samples)")

        distances    = [v["distance_km"] for v in results.values()]
        avg_distance = np.mean(distances)
        print(f"\nOverall average distance: {avg_distance:.2f} km")

        if return_result:
            return results



    # ------------------------------------------------------------------
    # RANDOM KFOLD CROSS-VALIDATION
    # ------------------------------------------------------------------



    def run_single_site(self, return_result=True):
        site_tree_ids = set(GEO_DICT[32])  # Example: replace with actual site key or pass as argument

        test_samples = self.test_candidates[self.test_candidates["matchname"].isin(site_tree_ids)].reset_index(drop=True)
        
        if test_samples.empty:
            print(f"No valid test samples found for site {site}. Skipping.")
            return None

        train_samples = self.samples[~self.samples['matchname'].isin(test_samples['matchname'])].reset_index(drop=True)
        
        self.contamination_checker(train_samples, test_samples)

        # 1. drop first
        train_samples, test_samples, current_features = self.drop_uniform_and_constant_columns(
            train_samples, test_samples, self.features
        )

        # 2. standardize on cleaned data with updated feature list
        train_samples_st, test_samples_st, env_df_st, env_cols_out, scalers = self.standardizer(
            train_samples, test_samples, spearman_threshold=self.spearman_threshold,
            features_override=current_features
        )
        
        env_columns_current = env_cols_out if env_cols_out is not None else self.env_columns

        print(test_samples["matchname"].values[0])
        print(self.spearman_threshold, "spearman threshold used for filtering env vars")
        if self.main_method == "GPR":
            results = run_gpr_pipeline(
                train_samples_st, current_features, env_df_st, env_columns_current, test_samples_st,
                outfile=f"{OUTPUT_FILE}",
                use_environmental_vars=self.use_env_var,
                grid_resolution=GRID_RESOLUTION,
                n_iters=self.n_iters,
                lr=self.lr,
                completeness_required=self.completeness_required,
                plot_isoscapes_flag=self.plot_isoscapes_flag,
                plot_hpd=self.plot_hpd,
                bbox=self.BBOX,
                prior_type=self.prior_type,
                verbose=self.verbose,
                mean=self.mean,
                noise_init=self.noise_init, kde_distr = self.kde_distr, correlation_threshold=self.correlation_threshold,
                per_type_params=self.per_type_params, 
                scalers=scalers, regression = self.regression)   
            

        elif self.main_method == "random":
            results = run_random_pipeline(test_samples)
        elif self.main_method == "RF_GPR":
            results = run_RF_gpr_pipeline(
                train_samples_st, current_features, env_df_st, env_columns_current, test_samples_st,
                outfile=f"{OUTPUT_FILE}/random_rf_gpr",
                use_environmental_vars=self.use_env_var,
                grid_resolution=GRID_RESOLUTION,
                n_iters=self.n_iters, lr=self.lr,
                completeness_required=self.completeness_required,
                plot_isoscapes_flag=self.plot_isoscapes_flag,
                bbox=self.BBOX, prior_type=self.prior_type,
                verbose=self.verbose, mean=None, correlation_threshold=self.correlation_threshold, 
                per_type_params=self.per_type_params, regression=self.regression, scalers=scalers
            )
        else:
            print(f"Method {self.main_method} does not exist")

        site_distances = {}
        for sample_id, data in results.items():
            if 'sample_name' in data:
                matchname = data['sample_name']
                site_num  = get_site_name(matchname)
                distance  = data['distance_km']
                site_distances.setdefault(site_num, []).append(distance)

        if site_distances:
            print(f"\n=== Average distance per site ===")
            for site in sorted(site_distances.keys()):
                avg_dist  = np.mean(site_distances[site])
                n_samples = len(site_distances[site])
                print(f"Site {site}: avg distance is {avg_dist:.2f} km (n={n_samples} samples)")

        distances    = [v["distance_km"] for v in results.values()]
        avg_distance = np.mean(distances)
        print(f"\nOverall average distance: {avg_distance:.2f} km")

        if return_result:
            return results
        
        
        return self.run_random_test(return_result=return_result)
    





    def run_kfold_random(self, return_result = True):
        print("running K-fold random")
        
        kf = KFold(n_splits=15, shuffle=True, random_state = 42)
        result_list = [] 
        # scale env vars
        
        

        for fold, (train_idx, test_idx) in enumerate(kf.split(self.test_candidates), 1):
            if fold < 8:
                continue  # skip first 9 folds for faster iteration during development
            print(f"\n=== Fold {fold + 1} ===")
            fold_dict = { f"{fold + 1}": None}
            #fold_dir = f"{OUTPUT_FILE}/{self.test_method}/fold{fold+1}"


            test_samples = self.test_candidates.iloc[test_idx][
                        ["Latitude", "Longitude", 'matchname'] + self.features + self.env_columns
                    ].reset_index(drop=True)
            
            print(test_samples['matchname'])
           
            # Select train_samples as all samples not in test_samples
           
            train_samples = self.samples[~self.samples['matchname'].isin(test_samples['matchname'])].reset_index(drop=True)
            # Narrow down train_samples to only self.features columns
            # Drop 'matchname' column from train_samples

            self.contamination_checker(train_samples, test_samples)

            # 1. drop first
            train_samples, test_samples, current_features = self.drop_uniform_and_constant_columns(
                train_samples, test_samples, self.features
            )

            # 2. standardize on cleaned data with updated feature list
            train_samples_st, test_samples_st, env_df_st, env_cols_out, scalers = self.standardizer(
            train_samples, test_samples, spearman_threshold=self.spearman_threshold,
            features_override=current_features   )
            
            env_columns_current = env_cols_out if env_cols_out is not None else self.env_columns
            fold_results = None
            print("Total samples:", len(self.samples))
            print("Test candidates after completeness filter:", len(self.test_candidates))

            completeness = (
                self.test_candidates[self.features]
                .notna()
                .mean(axis=1) * 100
            )

            print(completeness.describe())


            #print("NUMBER OF TEST SAMPLES", len(test_samples))
            if self.main_method == "GPR":
                fold_results = run_gpr_pipeline(
                    train_samples_st, current_features, env_df_st,env_columns_current, test_samples_st,
                    outfile=f"{OUTPUT_FILE}/KF_RND",
                    use_environmental_vars=self.use_env_var,
                    grid_resolution=GRID_RESOLUTION,
                    n_iters=self.n_iters,
                    lr=self.lr,
                    completeness_required=self.completeness_required,
                    plot_isoscapes_flag=self.plot_isoscapes_flag,
                    plot_hpd=self.plot_hpd,
                    bbox=self.BBOX,
                    prior_type=self.prior_type,
                    verbose=self.verbose,
                    mean=self.mean,
                    noise_init=self.noise_init, 
                    kde_distr = self.kde_distr,
                    correlation_threshold=self.correlation_threshold, per_type_params=self.per_type_params, fold=fold,
                scalers=scalers, regression = self.regression)   
                
            elif self.main_method == "random":
                fold_results = run_random_pipeline(test_samples)
            elif self.main_method == "RF_GPR":
                fold_results = run_RF_gpr_pipeline(train_samples_st,  current_features, env_df_st, env_columns_current, test_samples_st, use_environmental_vars=self.use_env_var, grid_resolution=GRID_RESOLUTION, n_iters=self.n_iters,fold = fold,  lr=self.lr, completeness_required=self.completeness_required, plot_isoscapes_flag=self.plot_isoscapes_flag, bbox=self.BBOX, prior_type=self.prior_type, verbose=self.verbose, mean=self.mean)
            else: 
                print(f"Method {self.main_method} does not excist")


            if fold_results is None:
                fold_dict[f"{fold + 1}"] = None
            else:
                fold_dict[f"{fold + 1}"] = fold_results            # Save results after every fold
            result_list.append(fold_dict)
       
    

        # Save all results to CSV file with sample locations and predictions
        results_data = []
        for fold_dict in result_list:
            fold_num = list(fold_dict.keys())[0]
            fold_results = fold_dict[fold_num]
            if fold_results is not None:
                for sample_id, data in fold_results.items():
                    results_data.append({
                    'fold': fold_num,
                    'sample_id': sample_id,
                    'sample_name': data.get('sample_name', ''),
                    'real_lat': data.get('real_lat', ''),
                    'real_lon': data.get('real_lon', ''),
                    'pred_lat': data.get('pred_lat', ''),
                    'pred_lon': data.get('pred_lon', ''),
                    'distance_km': data.get('distance_km', '')
                    })
        """
        if results_data:
            results_df = pd.DataFrame(results_data)
            env_suffix = "F" if self.use_env_var is False else "T"
            filename = "out1/iso_test.csv" # f"output/{self.main_method.lower()}//runs//{self.feature_types}_{env_suffix}_KF_RND_TEST.csv"
            results_df.to_csv(filename, index=False)
            print(f"\nSaved predictions to {filename}")
            print(f"saved to {filename}")"""

        if return_result:
            return result_list

    
    def run_random_kfold_geographic(self, return_result = True):
        
        sites = list(GEO_DICT.keys())
        kf = KFold(n_splits=15, shuffle=True, random_state=42)
        result_list = [] 
        print(kf)

        sites = list(GEO_DICT.keys())

        start_fold = 0 
            

        for fold, (train_sites_idx, test_sites_idx) in enumerate(kf.split(sites), start=1):
            if fold < start_fold:
                print(f"Skipping fold {fold} (sites {test_sites_idx})")
                continue
            train_sites = [sites[i] for i in train_sites_idx]
            test_sites = [sites[i] for i in test_sites_idx]
            fold_results = None
            test_tree_ids = set(
                tree for site in test_sites for tree in GEO_DICT[site]
            )
            print(f"\n=== Fold {fold} === \n Test sites: {test_sites} \nTest tree IDs: {test_tree_ids}")

           
            train_samples = self.samples[~self.samples["matchname"].isin(test_tree_ids)].reset_index(drop=True)
            test_samples = self.test_candidates[self.test_candidates["matchname"].isin(test_tree_ids)][
            ["Latitude", "Longitude", 'matchname'] + self.features + self.env_columns
            ].reset_index(drop=True)
            if test_samples.empty:
                print(f"Skipping fold {fold}: no test samples")
                continue
           
            self.contamination_checker(train_samples, test_samples)
            train_samples, test_samples, current_features = self.drop_uniform_and_constant_columns(
                train_samples, test_samples, self.features
            )

            # 2. standardize on cleaned data with updated feature list
            train_samples_st, test_samples_st, env_df_st, env_cols_out, scalers = self.standardizer(
                train_samples, test_samples, spearman_threshold=self.spearman_threshold,
                features_override=current_features
            )
            
            env_columns_current = env_cols_out if env_cols_out is not None else self.env_columns

            fold_dict = { f"{fold + 1}": None}
            fold_dir = f"{OUTPUT_FILE}/{self.test_method}/fold{fold+1}"


            #print("NUMBER OF TEST SAMPLES", len(test_samples))
            if self.main_method == "GPR": 
                fold_results = run_gpr_pipeline(
                    train_samples_st, current_features, env_df_st, env_columns_current , test_samples_st,
                    outfile=fold_dir,
                    use_environmental_vars=self.use_env_var,
                    grid_resolution=GRID_RESOLUTION,
                    n_iters=self.n_iters,
                    lr=self.lr,
                    completeness_required=self.completeness_required,
                    plot_isoscapes_flag=self.plot_isoscapes_flag,
                    plot_hpd=self.plot_hpd,
                    bbox=self.BBOX,
                    prior_type=self.prior_type,
                    verbose=self.verbose,
                    mean=self.mean,noise_init=self.noise_init, 
                    kde_distr = self.kde_distr, fold=fold,
                    correlation_threshold=self.correlation_threshold, scalers = scalers, per_type_params=self.per_type_params, regression=self.regression
                )
                
            elif self.main_method == "random":
                fold_results = run_random_pipeline(test_samples)
            elif self.main_method == "RF_GPR":
                fold_results = run_RF_gpr_pipeline(train_samples_st,  current_features, env_df_st, env_columns_current, test_samples_st, fold = fold, outfile=f"{fold_dir}", use_environmental_vars=self.use_env_var, grid_resolution=GRID_RESOLUTION, n_iters=self.n_iters,
                                                    lr=self.lr, completeness_required=self.completeness_required, plot_isoscapes_flag=self.plot_isoscapes_flag, bbox=self.BBOX, prior_type=self.prior_type, verbose=self.verbose,  mean=None, correlation_threshold=self.correlation_threshold, 
                per_type_params=self.per_type_params, regression=self.regression, scalers=scalers
            )

            else: 
                print(f"Method {self.main_method} does not excist")

            if fold_results is None:
                fold_dict[f"{fold + 1}"] = None
            else:
                fold_dict[f"{fold + 1}"] = fold_results
            # Save results after every fold
            result_list.append(fold_dict)
        results_data = []
        for fold_dict in result_list:
            fold_num = list(fold_dict.keys())[0]
            fold_results = fold_dict[fold_num]
            if fold_results is not None:
                for sample_id, data in fold_results.items():
                    results_data.append({
                    'fold': fold_num,
                    'sample_id': sample_id,
                    'sample_name': data.get('sample_name', ''),
                    'real_lat': data.get('real_lat', ''),
                    'real_lon': data.get('real_lon', ''),
                    'pred_lat': data.get('pred_lat', ''),
                    'pred_lon': data.get('pred_lon', ''),
                    'distance_km': data.get('distance_km', '')
                    })
        """
        if results_data:
            results_df = pd.DataFrame(results_data)
            env_suffix = "F" if self.use_env_var is False else None
            results_df = pd.DataFrame(results_data)
            results_df.to_csv(f"output/{self.main_method.lower()}//{self.main_method}_{self.feature_types}_{env_suffix}_KF_GRD.csv", index=False)
            print(f"\nSaved predictions to output/{self.main_method.lower()}//{self.main_method}_{self.feature_types}_{env_suffix}_KF_GRD.csv")
            print(f"saved to output/{self.main_method.lower()}//{self.main_method}_{self.feature_types}_{env_suffix}_KF_GRD.csv")
        """


        
     
           
        if return_result:
            return result_list
        
        
    

    # ------------------------------------------------------------------
    # GEOGRAPHIC CROSS-VALIDATION
    # ------------------------------------------------------------------

    def run_geographic_cv(self, return_result = True):
        # Determine wind direction grouping

        wd = {
            "KF_GCN": "northern",
            "KF_GCE": "eastern",
            "KF_GCS": "southern",
            "KF_GCW": "western",
        }[self.test_method]

        sites = CARDINAL_SITE_CLUSTERS[wd]
        results_list = []

        for site in sites:
            test_tree_ids = set(GEO_DICT[site])
            test_samples = self.test_candidates[
                self.test_candidates["matchname"].isin(test_tree_ids)
            ]
            train_samples = self.samples[
                ~self.samples["matchname"].isin(test_tree_ids)
            ]

            site_dir = f"{OUTPUT_FILE}/{self.test_method}/site_{site}"
            self.contamination_checker(train_samples, test_samples)
            train_samples, test_samples, current_features = self.drop_uniform_and_constant_columns(...)


            train_samples_st, test_samples_st, env_df_st, env_cols_out, _ = self.standardizer(
            train_samples, test_samples , spearman_threshold=self.spearman_threshold     )
            env_columns_current = env_cols_out if env_cols_out is not None else self.env_columns

            # Transform TEST using TRAIN min/max
            if self.main_method == "GPR": 
                fold_results = run_gpr_pipeline(
                    train_samples_st, current_features, env_df_st, env_columns_current , test_samples_st,
                    outfile=site_dir,
                    use_environmental_vars=self.use_env_var,
                    grid_resolution=GRID_RESOLUTION,
                    n_iters=self.n_iters,
                    lr=self.lr,
                    completeness_required=self.completeness_required,
                    plot_isoscapes_flag=self.plot_isoscapes_flag,
                    plot_hpd=self.plot_hpd,
                    bbox=self.BBOX,
                    prior_type=self.prior_type,
                    verbose=self.verbose,
                    mean=self.mean,noise_init=self.noise_init, 
                    kde_distr = self.kde_distr,
                    correlation_threshold=self.correlation_threshold)
                
            elif self.main_method == "kriging": 
                fold_results = run_kriging_pipeline(samples_df = train_samples_st, isotopes=self.features, env_df=env_df_st, test_samples_df=test_samples_st, variogram_model = self.variogram_model, env_columns=env_columns_current, use_env_var=self.use_env_var )
            elif self.main_method == "random":
                fold_results = run_random_pipeline(test_samples)
            else: 
                print(f"Method {self.main_method} does not excist")

            results_list.append((site, fold_results))

        # Print average distance per site
        print(f"\n=== Average distance per site ===")
        for site, fold_results in results_list:
            if fold_results is not None:
                site_distances = {}
                for sample_id, data in fold_results.items():
                    if 'sample_name' in data:
                        matchname = data['sample_name']
                        site_num = get_site_name(matchname)  # Convert matchname to site number
                        distance = data['distance_km']
                        if site_num not in site_distances:
                            site_distances[site_num] = []
                        site_distances[site_num].append(distance)
                
                if site_distances:
                    for site_num in sorted(site_distances.keys()):
                        avg_distance = np.mean(site_distances[site_num])
                        n_samples = len(site_distances[site_num])
                        print(f"Site {site_num}: avg distance is {avg_distance:.2f} km (n={n_samples} samples)")
            else:
                print(f"Site {site}: No results")
       
        if return_result:
            return results_list
   

    # ------------------------------------------------------------------


# ============================================================
# USAGE
# ============================================================

if __name__ == "__main__":
    runner = ProvenanceRunner()
    runner.run()