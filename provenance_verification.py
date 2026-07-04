"""
verification.py
────────────────────────────────────────────────────────────────────────────
Multi-model provenance-verification pipeline.

Produces per-split (RND / GRD) figures:
  A  ROC curve             – one line per model, faded fold lines
  B  Calibration CDF       – true-location p-values vs uniform
  C  p-value distributions – true vs false, one panel per model
  D  p-value vs distance   – false candidates, one panel per model
  E  Rejection rate by distance – grouped bar chart, all models
"""

import os
import pickle
import matplotlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from haversine import haversine
from tqdm import tqdm
from Timbertracing_Thesis.config import GEO_DICT, DATA_PATH

import pandas as pd
import numpy as np


matplotlib.use('Agg')  # Switch to non-interactive backend

# ── Load sample metadata ──────────────────────────────────────────────────────
df_meta = pd.read_csv(DATA_PATH, sep=",", skipinitialspace=True,
                      usecols=["matchname", "Latitude", "Longitude"])
df_meta["matchname"] = df_meta["matchname"].str.strip()

# ── Build sample_id → (lat, lon) lookup ──────────────────────────────────────
coord_lookup = dict(zip(df_meta["matchname"],
                        zip(df_meta["Latitude"], df_meta["Longitude"])))

# ── Compute per-site mean coordinates from GEO_DICT ──────────────────────────
site_coords = []
for site_id, sample_ids in GEO_DICT.items():
    lats, lons = [], []
    for sid in sample_ids:
        sid = sid.strip()
        if sid in coord_lookup:
            lat, lon = coord_lookup[sid]
            lats.append(lat)
            lons.append(lon)
    if lats:
        site_coords.append((np.mean(lats), np.mean(lons)))

print(f"Extracted {len(site_coords)} site centroids from GEO_DICT")

# ── Configuration ────────────────────────────────────────────────────────────

ALPHA       = 0.05
DIST_BINS   = [50, 100, 200, 500,  1000]
DIST_LABELS = ["50–100", "100–200", "200–500", "500–1k"]
ALPHAS_GRID = np.linspace(0, 1, 250)          # for ROC / calibration sweeps

N_INSIDE  = 3    # false candidates within radius_km of true location
N_OUTSIDE = 6    # false candidates outside radius_km
RADIUS_KM = 200  # block-out radius
    
OUTPUT_DIR = "verification_plots"


LOG_MAPS = "log_maps"

MODEL_CONFIGS = [ {
        "label":  "RF-GPR (R-CV)",
        "color":  "#245819",
        "base_dir": os.path.join(LOG_MAPS, "RF_GPR", "RND"),
        "splits": ["RND"] } 

     ] 
""",', {
        "label":  "GPR Env (G-CV)",
        "color":  "#D98E04",
        "base_dir": os.path.join(LOG_MAPS, "GPR_ENVT", "GRD_HOI"),
        "splits": ["GRD"],
    }, {
        "label":  "RF-GPR (G-CV)",
        "color":  "#245819",
        "base_dir": os.path.join(LOG_MAPS, "RF_GPR", "GRD"),
        "splits": ["GRD"],
    }

{
        "label":  "GPR No Env (G-CV)",
        "color":  "#5D6D7E",
        "base_dir": os.path.join(LOG_MAPS, "GPR_ENVF", "GRD"),
        "splits": ["GRD"],
    }, {
        "label":  "GPR Env (G-CV)",
        "color":  "#3A9B6F",
        "base_dir": os.path.join(LOG_MAPS, "GPR_ENVT", "GRD"),
        "splits": ["GRD"],
    }
{
        "label":  "GPR No Env (R-CV)",
        "color":  "#7A8DA3",
        "base_dir": os.path.join(LOG_MAPS, "GPR_ENVF", "RND"),
        "splits": ["RND"],
    }
    {
        "label":  "GPR Env (R-CV)",
        "color":  "#D98E04",
        "base_dir": os.path.join(LOG_MAPS, "GPR_ENVT", "RND"),
        "splits": ["RND"],
    }, {
        "label":  "RF-GPR (R-CV)",
        "color":  "#245819",
        "base_dir": os.path.join(LOG_MAPS, "RF_GPR", "RND"),
        "splits": ["RND"] } ] 
 
{
        "label":  "GPR Env (G-CV)",
        "color":  "#D98E04",
        "base_dir": os.path.join(LOG_MAPS, "GPR_ENVT", "GRD_HOI"),
        "splits": ["GRD"],
    }
    ,
     {
        "label":  "GPR No Env (G-CV)",
        "color":  "#5D6D7E",
        "base_dir": os.path.join(LOG_MAPS, "GPR_ENVF", "GRD"),
        "splits": ["GRD"],
    }, 
      {
        "label":  "RF-GPR (G-CV)",
        "color":  "#245819",
        "base_dir": os.path.join(LOG_MAPS, "RF_GPR", "GRD"),
        "splits": ["GRD"],
    },
        
    
    }]"""


# ── Helpers ──────────────────────────────────────────────────────────────────

def compute_p_value(log_L: np.ndarray, idx_star: int) -> float:
    """Fraction of locations at least as likely as idx_star."""
    return float(np.mean(log_L >= log_L[idx_star]))


def get_block_mask(coords: np.ndarray, center: tuple, radius_km: float) -> np.ndarray:
    mask = np.zeros(len(coords), dtype=bool)
    for i, (lat, lon) in enumerate(coords):
        if haversine(center, (lat, lon)) <= radius_km:
            mask[i] = True
    return mask

def plot_confusion_and_pvalue(model_data, active_labels, COLOR, split, outdir):
    """
    One row per model: [confusion matrix | -value distribution]
    """
    split_title = "Random cross-validation" if split == "RND" else "Geographic cross-validation"
    n = len(active_labels)
    fig, axes = plt.subplots(n, 2, figsize=(10, 4.2 * n))
    if n == 1:
        axes = axes[np.newaxis, :]   # ensure 2-D indexing works for single model

    for row, lb in enumerate(active_labels):
        c  = COLOR[lb]
        tr = pool_true(model_data,  lb)
        fr = pool_false(model_data, lb)

        # ── Left: confusion matrix ────────────────────────────────────────
        ax_cm = axes[row, 0]

        tp = int(tr["p_value"].le(ALPHA).sum())
        fn = int(tr["p_value"].gt(ALPHA).sum())
        fp = int(fr["accepted"].sum())
        tn = int((~fr["accepted"]).sum())

        cm      = np.array([[tp, fn], [fp, tn]], dtype=float)
        cm_norm = cm / cm.sum(axis=1, keepdims=True)

        im = ax_cm.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")

        for i in range(2):
            for j in range(2):
                raw   = int(cm[i, j])
                pct   = cm_norm[i, j] * 100
                color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax_cm.text(j, i, f"{raw}\n({pct:.1f}%)",
                           ha="center", va="center",
                           fontsize=11, color=color, fontweight="bold")

        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Accepted\n(ep ≤ α)", "Rejected\n(ep > α)"], fontsize=15)
        ax_cm.set_yticklabels(["True origin", "False origin"], fontsize=15)
        ax_cm.set_xlabel("Predicted", fontsize=15)
        ax_cm.set_ylabel("Actual",    fontsize=15)
        #ax_cm.set_title(lb, fontsize=20, color=c, fontweight="bold")
        plt.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04,
                     format=mticker.PercentFormatter(xmax=1))

        # ── Right: p-value distribution ───────────────────────────────────
        ax_pv = axes[row, 1]

        ax_pv.hist(tr["p_value"], bins=50, alpha=0.65,
                   color="steelblue", label="True",  density=True)
        ax_pv.hist(fr["p_value"], bins=50, alpha=0.65,
                   color="tomato",    label="False", density=True)
        ax_pv.axvline(ALPHA, color="black", linestyle="--", linewidth=1.4,
                      label=f"α = {ALPHA}")
        #ax_pv.set_title(lb, fontsize=15, color=c, fontweight="bold")
        ax_pv.set_xlabel("ep-value  ep(s*)", fontsize=15)
        ax_pv.set_ylabel("Density",        fontsize=15)
        ax_pv.legend(fontsize=12)
        ax_pv.grid(True, alpha=0.3)

        fig.suptitle(
            f"Confusion matrix & ep-value distribution \n {lb[:-7]} under {split_title}  (α = {ALPHA})",
            fontsize=15, color=c, fontweight="bold"
        )
        plt.tight_layout()
        path = os.path.join(outdir, f"confusion_and_pvalue_{split}.png")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {path}")

def print_model_accuracies(model_data, active_labels, split):
    print(f"\n{'='*60}")
    print(f"  DETAILED PERFORMANCE METRICS [{split}]")
    print(f"{'='*60}")
    
    for lb in active_labels:
        print("\n", lb)

        fr = pool_false(model_data, lb).copy()

        fr["dist_bin"] = pd.cut(
            fr["distance_km"],
            bins=DIST_BINS,
            labels=DIST_LABELS,
            right=False
        )

        print(
            fr.groupby("dist_bin")
            .agg(
                n=("accepted", "size"),
                rejection=("accepted",
                            lambda x: (~x).mean())
            )
        )
        tr = pool_true(model_data, lb)
        fr = pool_false(model_data, lb)

        n_true = len(tr)
        n_false = len(fr)
        
        if n_true == 0 or n_false == 0:
            print(f"\n{lb}: Insufficient data.")
            continue

        # Calculations
        tp = tr["p_value"].le(ALPHA).sum()
        fn = n_true - tp
        
        fp = fr["p_value"].le(ALPHA).sum()
        tn = n_false - fp

        # Metrics
        tpr = tp / n_true  # Sensitivity / Recall
        fpr = fp / n_false # Type I Error
        acc = (tp + tn) / (n_true + n_false)
        w_acc = (tpr + (tn / n_false)) / 2

        print(f"\nMODEL: {lb}")
        print(f"{'-'*30}")
        print(f"CONFUSION MATRIX:")
        print(f"                | Predicted Acc | Predicted Rej |")
        print(f"Actual True     | {tp:13d} | {fn:13d} | (Total: {n_true})")
        print(f"Actual False    | {fp:13d} | {tn:13d} | (Total: {n_false})")
        print(f"{'-'*30}")
        print(f"Accuracy:          {acc:.4f}")
        print(f"Weighted Accuracy: {w_acc:.4f}")
        print(f"Sensitivity (TPR): {tpr:.4f}")
        print(f"False Pos. Rate:   {fpr:.4f}")


def save_correct_true_samples(model_data, active_labels, split, outdir):
    """
    Save one txt file per model containing sample names whose
    true origin was correctly accepted (p <= ALPHA).
    """
    txt_dir = os.path.join(outdir, "correct_true_samples")
    os.makedirs(txt_dir, exist_ok=True)

    for lb in active_labels:
        tr = pool_true(model_data, lb)

        correct = tr.loc[tr["p_value"] <= ALPHA, "sample_name"]

        safe_name = (
            lb.replace(" ", "_")
              .replace("(", "")
              .replace(")", "")
              .replace("/", "_")
        )

        outfile = os.path.join(
            txt_dir,
            f"{safe_name}_{split}_correct_true_samples.txt"
        )

        with open(outfile, "w") as f:
            for sample in sorted(correct):
                f.write(f"{sample}\n")

        print(f"  Saved {len(correct)} samples → {outfile}")


def plot_confusion_matrices(model_data, active_labels, COLOR, split, outdir):
    """
    One confusion-matrix panel per model.
 
    Rows  = actual class   (True origin / False origin)
    Cols  = predicted class (Accepted p≤α / Rejected p>α)
 
    True-origin  accepted → TP   (correct provenance confirmation)
    True-origin  rejected → FN   (missed confirmation)
    False-origin accepted → FP   (false positive / fraudulent claim accepted)
    False-origin rejected → TN   (correct rejection)

    """
    split_title = "Random cross-validation" if split == "RND" else "Geographic cross-validation"
    n = len(active_labels)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.2))
    if n == 1:
        axes = [axes]
 
    for ax, lb in zip(axes, active_labels):
        c  = COLOR[lb]
        tr = pool_true(model_data,  lb)
        fr = pool_false(model_data, lb)
 
        tp = int(tr["p_value"].le(ALPHA).sum())   # true  origin, accepted
        fn = int(tr["p_value"].gt(ALPHA).sum())   # true  origin, rejected
        fp = int(fr["accepted"].sum())             # false origin, accepted
        tn = int((~fr["accepted"]).sum())          # false origin, rejected
 
        cm = np.array([[tp, fn],
                       [fp, tn]], dtype=float)
 
        # Row-normalised version for colour scale
        cm_norm = cm / cm.sum(axis=1, keepdims=True)
 
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
 
        # Annotate each cell with raw count + percentage
        for i in range(2):
            for j in range(2):
                raw  = int(cm[i, j])
                pct  = cm_norm[i, j] * 100
                text = f"{raw}\n({pct:.1f}%)"
                color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(j, i, text, ha="center", va="center",
                        fontsize=11, color=color, fontweight="bold")
 
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Accepted\n(p ≤ α)", "Rejected\n(p > α)"], fontsize=10)
        ax.set_yticklabels(["True origin", "False origin"], fontsize=10)
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("Actual",    fontsize=11)
        ax.set_title(lb, fontsize=11, color=c, fontweight="bold", pad=10)
 
        # Per-panel metrics below title
        n_true  = tp + fn
        n_false = fp + tn
        tpr = tp / n_true  if n_true  else float("nan")
        fpr = fp / n_false if n_false else float("nan")
        acc = (tp + tn) / (n_true + n_false) if (n_true + n_false) else float("nan")
        w_acc = 0.5 * (tpr + (tn / n_false if n_false else float("nan")))
 
      
 
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                     format=mticker.PercentFormatter(xmax=1))
 
    fig.suptitle(f"Confusion matrices  under {split_title} \n (α={ALPHA})", fontsize=13, y=1.02)
    plt.tight_layout()
    path = os.path.join(outdir, f"confusion_matrices_{split}.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

def sample_candidates(coords, land_mask, true_coord,
                      n_inside=N_INSIDE, n_outside=N_OUTSIDE,
                      radius_km=RADIUS_KM):
    block_mask  = get_block_mask(coords, true_coord, radius_km)
    inside_idx  = np.where( block_mask & land_mask)[0]
    outside_idx = np.where(~block_mask & land_mask)[0]
    inside_sel  = np.random.choice(inside_idx,
                                   size=min(n_inside,  len(inside_idx)),  replace=False)
    outside_sel = np.random.choice(outside_idx,
                                   size=min(n_outside, len(outside_idx)), replace=False)
    return np.concatenate([inside_sel, outside_sel])


# ── Data loading ─────────────────────────────────────────────────────────────
"""
def load_fold(fold_path: str) -> dict | None:
    """
   ### Load all .npz files in fold_path and return
    #{"true_rows": DataFrame, "false_rows": DataFrame}.
    #Returns None if the folder contains no .npz files.###
"""
    true_rows  = []
    false_rows = []

    npz_files = [f for f in os.listdir(fold_path) if f.endswith(".npz")]
    if not npz_files:
        return None

    for fname in tqdm(npz_files, desc=os.path.basename(fold_path), leave=False):
        data       = np.load(os.path.join(fold_path, fname))
        log_L      = data["log_L"]
        coords     = data["coords"]
        true_coord = tuple(data["true_coord"])
        land_mask  = data["land_mask"]

        # ── true candidate ────────────────────────────────────────────────
        true_idx = int(np.argmin(
            (coords[:, 0] - true_coord[0]) ** 2 +
            (coords[:, 1] - true_coord[1]) ** 2
        ))
        p_true = compute_p_value(log_L, true_idx)
        true_rows.append({"p_value": p_true})

        # ── false candidates ──────────────────────────────────────────────
        cand_idx = sample_candidates(coords, land_mask, true_coord)
        for idx in cand_idx:
            p    = compute_p_value(log_L, idx)
            dist = haversine(true_coord, tuple(coords[idx]))
            false_rows.append({
                "p_value":     p,
                "distance_km": dist,
                # p small → high likelihood → provenance claim accepted (false positive)
                # p large → low likelihood  → provenance claim rejected (correct)
                "accepted":    p <= ALPHA,
            })

    return {
        "true_rows":  pd.DataFrame(true_rows),
        "false_rows": pd.DataFrame(false_rows),
    }"""

def load_fold(fold_path: str) -> dict | None:
    true_rows  = []
    false_rows = []
    raw_items  = []   # ← raw arrays for map plotting

    npz_files = [f for f in os.listdir(fold_path) if f.endswith(".npz")]
      # Limit to first 6 files for testing/debugging
    if not npz_files:
        return None

    for fname in tqdm(npz_files, desc=os.path.basename(fold_path), leave=False):
        data       = np.load(os.path.join(fold_path, fname))
        log_L      = data["log_L"]
        coords     = data["coords"]
        true_coord = tuple(data["true_coord"])
        land_mask  = data["land_mask"]
        log_L = np.where(np.isfinite(log_L), log_L, -np.inf)

        # ── store raw for map plots ───────────────────────────────────────
        raw_items.append({
            "log_L":      log_L,
            "coords":     coords,
            "true_coord": true_coord,
            "land_mask":  land_mask,
        })

        # ── true candidate ────────────────────────────────────────────────
        true_idx = int(np.argmin(
            (coords[:, 0] - true_coord[0]) ** 2 +
            (coords[:, 1] - true_coord[1]) ** 2
        ))
        p_true = compute_p_value(log_L, true_idx)
        true_rows.append({"p_value": p_true})

        # ── false candidates ──────────────────────────────────────────────
        cand_idx = sample_candidates(coords, land_mask, true_coord)
        for idx in cand_idx:
            p    = compute_p_value(log_L, idx)
            dist = haversine(true_coord, tuple(coords[idx]))
            false_rows.append({
                "p_value":     p,
                "distance_km": dist,
                "accepted":    p <= ALPHA,
            })
        

    return {
        "true_rows":  pd.DataFrame(true_rows),
        "false_rows": pd.DataFrame(false_rows),
        "_raw":       raw_items,   # ← this is what plot_credible_region_maps reads
    }


def load_model_data(cfg: dict) -> list[dict]:
    """
    base_dir = log_maps/<MODEL>/<SPLIT>/
    Expected layout:
        base_dir/
            1/   *.npz
            2/   *.npz
            3/   *.npz
    Fold subdirectories are sorted numerically (1, 2, 3, …).
    """
    base = cfg["base_dir"]
    if not os.path.isdir(base):
        print(f"  ⚠  Missing: {base}")
        return []

    fold_dirs = sorted(
        [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))],
        key=lambda x: int(x) if x.isdigit() else x,
    )

    if not fold_dirs:
        print(f"  ⚠  No fold subdirectories in {base}")
        return []

    folds = []
    for fd in fold_dirs:
        result = load_fold(os.path.join(base, fd))
        if result is not None:
            folds.append(result)
    return folds


# ── Plotting utilities ───────────────────────────────────────────────────────

def pool_true(model_data: dict, label: str) -> pd.DataFrame:
    return pd.concat([r["true_rows"] for r in model_data[label]], ignore_index=True)


def pool_false(model_data: dict, label: str) -> pd.DataFrame:
    return pd.concat([r["false_rows"] for r in model_data[label]], ignore_index=True)


def print_model_accuracies(model_data, active_labels, split):
    """
    Print per-model metrics for a split.
    - accuracy: standard accuracy over true and false candidates
    - weighted_accuracy: class-weighted accuracy (equal true/false class weight)
    """
    print(f"\nPer-model accuracy metrics [{split}]:")
    for lb in active_labels:
        tr = pool_true(model_data, lb)
        fr = pool_false(model_data, lb)

        n_true = len(tr)
        n_false = len(fr)
        if n_true == 0 or n_false == 0:
            print(f"  {lb}: skipped (insufficient samples)")
            continue

        # True candidate should be accepted (p <= alpha); false should be rejected.
        correct_true = tr["p_value"].le(ALPHA).sum()
        correct_false = (~fr["accepted"]).sum()

        accuracy = (correct_true + correct_false) / (n_true + n_false)

        # Equal class contribution regardless of class size.
        w_true = 1.0 / n_true
        w_false = 1.0 / n_false
        weighted_accuracy = (
            (w_true * correct_true) + (w_false * correct_false)
        ) / ((w_true * n_true) + (w_false * n_false))

        print(
            f"  {lb}: accuracy={accuracy:.4f} | weighted_accuracy={weighted_accuracy:.4f} "
            f"(n_true={n_true}, n_false={n_false})"
        )


# ── Plot A: ROC curve ────────────────────────────────────────────────────────

def plot_roc(model_data, active_labels, COLOR, split, outdir):
    fig, ax = plt.subplots(figsize=(6, 6))

    for lb in active_labels:
        c = COLOR[lb]
        fold_tprs, fold_fprs = [], []
        for r in model_data[lb]:
            tr = r["true_rows"]
            fr = r["false_rows"]
            tprs_ = [tr["p_value"].le(a).mean() for a in ALPHAS_GRID]
            fprs_ = [fr["p_value"].le(a).mean() for a in ALPHAS_GRID]
            fold_tprs.append(tprs_)
            fold_fprs.append(fprs_)
            ax.plot(fprs_, tprs_, color=c, linewidth=0.8, alpha=0.25)
        ax.plot(np.mean(fold_fprs, axis=0),
                np.mean(fold_tprs, axis=0),
                color=c, linewidth=2.5, label=lb)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate",  fontsize=13)
    ax.set_title(f"ROC curve  [{split}]", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(outdir, f"roc_curve_{split}.png")
    plt.savefig(path, dpi=300);  plt.close()
    print(f"  Saved: {path}")


# ── Plot B: Calibration CDF ──────────────────────────────────────────────────

def plot_calibration(model_data, active_labels, COLOR, split, outdir):
    fig, ax = plt.subplots(figsize=(6, 6))

    for lb in active_labels:
        c = COLOR[lb]
        for r in model_data[lb]:
            sp = np.sort(r["true_rows"]["p_value"].values)
            ec = np.arange(1, len(sp) + 1) / len(sp)
            ax.plot(sp, ec, color=c, linewidth=0.8, alpha=0.25)
        sp_all = np.sort(pool_true(model_data, lb)["p_value"].values)
        ec_all = np.arange(1, len(sp_all) + 1) / len(sp_all)
        ax.plot(sp_all, ec_all, color=c, linewidth=2.5, label=lb)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Ideal (Uniform)")
    ax.set_xlabel("p-value", fontsize=13)
    ax.set_ylabel("Cumulative probability", fontsize=13)
    ax.set_title(f"Calibration – true locations  [{split}]", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(outdir, f"calibration_curve_{split}.png")
    plt.savefig(path, dpi=300);  plt.close()
    print(f"  Saved: {path}")


# ── Plot C: p-value distributions ───────────────────────────────────────────

def plot_pvalue_distributions(model_data, active_labels, COLOR, split, outdir):
    n = len(active_labels)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, lb in zip(axes, active_labels):
        c  = COLOR[lb]
        pt = pool_true(model_data,  lb)["p_value"]
        pf = pool_false(model_data, lb)["p_value"]
        ax.hist(pt, bins=20, alpha=0.65, color="steelblue", label="True",  density=True)
        ax.hist(pf, bins=20, alpha=0.65, color="tomato",    label="False", density=True)
        ax.axvline(ALPHA, color="black", linestyle="--", linewidth=1.4,
                   label=f"α={ALPHA}")
        ax.set_title(lb, fontsize=12, color=c, fontweight="bold")
        ax.set_xlabel("p-value  p(s*)", fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)

    axes[0].set_ylabel("Density", fontsize=11)
    fig.suptitle(f"p-value distributions  [{split}]", fontsize=13)
    plt.tight_layout()
    path = os.path.join(outdir, f"pvalue_distributions_{split}.png")
    plt.savefig(path, dpi=300);  plt.close()
    print(f"  Saved: {path}")


# ── Plot D: p-value vs distance ──────────────────────────────────────────────

def plot_pvalue_vs_distance(model_data, active_labels, COLOR, split, outdir):
    n = len(active_labels)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, lb in zip(axes, active_labels):
        c    = COLOR[lb]
        df_f = pool_false(model_data, lb)
        dot_colors = df_f["accepted"].map({True: "tomato", False: "steelblue"})
        ax.scatter(df_f["distance_km"], df_f["p_value"],
                   c=dot_colors, alpha=0.45, s=14, edgecolors="none")
        ax.axhline(ALPHA, color="black", linestyle="--", linewidth=1.4)
        ax.set_title(lb, fontsize=12, color=c, fontweight="bold")
        ax.set_xlabel("Distance from true origin (km)", fontsize=11)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("p-value  p(s*)", fontsize=11)

    legend_handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='tomato',
               markersize=8, label=f'Accepted  p ≤ {ALPHA}  (false +)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='steelblue',
               markersize=8, label=f'Rejected  p > {ALPHA}  (correct)'),
        Line2D([0], [0], color='black', linestyle='--', label=f'α={ALPHA}'),
    ]
    fig.legend(handles=legend_handles, fontsize=9,
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"p-value vs distance – false candidates  [{split}]", fontsize=13)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    path = os.path.join(outdir, f"pvalue_vs_distance_{split}.png")
    plt.savefig(path, dpi=300, bbox_inches="tight");  plt.close()
    print(f"  Saved: {path}")


# ── Plot E: Rejection rate by distance (grouped bars) ───────────────────────

def plot_rejection_rate_by_distance(model_data, active_labels, COLOR, split, outdir):
    # Build per-model rejection rates per distance bin (mean ± std across folds)
    rej_data = {}
    for lb in active_labels:
        mat = {}
        for r in model_data[lb]:
            fr = r["false_rows"].copy()
            fr["dist_bin"] = pd.cut(fr["distance_km"],
                                    bins=DIST_BINS, labels=DIST_LABELS, right=False)
            rbd = (fr.groupby("dist_bin", observed=True)["accepted"]
                     .agg(rejection_rate=lambda x: (~x).mean())
                     .reset_index())
            for _, row in rbd.iterrows():
                mat.setdefault(row["dist_bin"], []).append(row["rejection_rate"])
        rej_data[lb] = mat

    # Only keep bins that have data for at least one model
    labels_with_data = [dl for dl in DIST_LABELS
                        if any(dl in rej_data[lb] for lb in active_labels)]

    n_models = len(active_labels)
    x_pos    = np.arange(len(labels_with_data))
    bar_w    = 0.8 / n_models
    offsets  = np.linspace(-(n_models - 1) / 2,
                            (n_models - 1) / 2, n_models) * bar_w

    fig, ax = plt.subplots(figsize=(10, 5))
    for offset, lb in zip(offsets, active_labels):
        c     = COLOR[lb]
        means = [np.mean(rej_data[lb].get(dl, [np.nan])) for dl in labels_with_data]
        stds  = [np.std( rej_data[lb].get(dl, [np.nan])) for dl in labels_with_data]
        ax.bar(x_pos + offset, means, width=bar_w, yerr=stds, capsize=3,
               color=c, alpha=0.85, edgecolor="white", label=lb,
               error_kw=dict(ecolor="black", elinewidth=1.0))

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_with_data, rotation=30, ha="right")
    ax.set_xlabel("Distance from true origin (km)", fontsize=13)
    ax.set_ylabel("Rejection rate", fontsize=13)
    ax.set_title(f"Rejection rate vs distance  [{split}]", fontsize=13)
    ax.set_ylim(0, 1.08)
    #ax.axhline(1 - ALPHA, color="tomato", linestyle="--", linewidth=1.5,
     #          label=f"Expected @ α={ALPHA}")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(outdir, f"rejection_rate_by_distance_{split}.png")
    plt.savefig(path, dpi=300);  plt.close()
    print(f"  Saved: {path}")



# ── Plot F: Map of 95% HDR + true location (RBF-interpolated) ───────────────

def get_hdr_mask(log_L: np.ndarray, land_mask: np.ndarray,
                 level: float = 0.95):
    """
    Highest-Density Region: smallest set of land cells whose
    cumulative probability mass >= `level`.
    Returns (bool mask, normalised probability array).
    """
    log_L_stable = log_L - log_L.max()
    prob = np.exp(log_L_stable) * land_mask
    prob /= prob.sum()
    order      = np.argsort(-prob)
    cumulative = np.cumsum(prob[order])
    cutoff     = np.searchsorted(cumulative, level)
    mask = np.zeros(len(log_L), dtype=bool)
    mask[order[:cutoff + 1]] = True
    return mask, prob


def interpolate_log_likelihood(log_L: np.ndarray,
                                coords: np.ndarray,
                                land_mask: np.ndarray,
                                grid_resolution: float = 0.5) -> tuple:
    """
    Interpolate a sparse site-level log-likelihood surface onto a dense
    regular lat/lon grid using RBF (thin-plate spline) interpolation.

    Parameters
    ----------
    log_L           : (N,) log-likelihoods at site/grid-point locations
    coords          : (N, 2) array of (lat, lon)
    land_mask       : (N,) boolean land mask for the input coords
    grid_resolution : output grid spacing in degrees

    Returns
    -------
    grid_log_L      : (M,) interpolated log-likelihoods on dense grid
    grid_coords     : (M, 2) lat/lon coordinates of dense grid (land only)
    grid_land_mask  : (M,) land mask for dense grid
    """
    from scipy.interpolate import RBFInterpolator

    # ── 1. Fit RBF on land points only ───────────────────────────────────────
    land_idx  = np.where(land_mask)[0]
    src_lats  = coords[land_idx, 0]
    src_lons  = coords[land_idx, 1]
    src_logL  = log_L[land_idx]

    # Normalise log_L to zero-mean before fitting for numerical stability
    logL_mean = src_logL.mean()
    logL_std  = src_logL.std() + 1e-12
    src_logL_norm = (src_logL - logL_mean) / logL_std

    rbf = RBFInterpolator(
        np.column_stack([src_lats, src_lons]),
        src_logL_norm,
        kernel="thin_plate_spline",
        smoothing=0.1,          # small smoothing; increase to 1–5 if too spiky
    )

    # ── 2. Build dense output grid ────────────────────────────────────────────
    lat_min, lat_max = coords[:, 0].min(), coords[:, 0].max()
    lon_min, lon_max = coords[:, 1].min(), coords[:, 1].max()

    dense_lats = np.arange(lat_min, lat_max + grid_resolution, grid_resolution)
    dense_lons = np.arange(lon_min, lon_max + grid_resolution, grid_resolution)
    LON_grid, LAT_grid = np.meshgrid(dense_lons, dense_lats)

    dense_coords = np.column_stack([LAT_grid.ravel(), LON_grid.ravel()])

    # ── 3. Evaluate RBF on dense grid ────────────────────────────────────────
    dense_logL_norm = rbf(dense_coords)
    dense_logL      = dense_logL_norm * logL_std + logL_mean   # un-normalise

    # ── 4. Build land mask for dense grid via nearest-neighbour lookup ────────
    # A dense point is "land" if its nearest original point is land
    from scipy.spatial import cKDTree
    tree            = cKDTree(coords)
    _, nn_idx       = tree.query(dense_coords, k=1)
    dense_land_mask = land_mask[nn_idx].astype(float)

    return dense_logL, dense_coords, dense_land_mask, (LON_grid, LAT_grid)


def plot_credible_region_maps(model_data, active_labels, COLOR, split, outdir,
                               max_samples: int = 12,
                               site_coords=None,
                               grid_resolution: float = 0.5):
    """
    For each model, plot up to `max_samples` maps showing:
      - 95% HDR on an RBF-interpolated dense grid, shaded by probability
      - Training site locations (triangles)
      - True sample location (blue star)
    """
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
    except ImportError:
        print("  ⚠  cartopy not installed – skipping credible region maps.")
        print("      Install with: pip install cartopy")
        return

    for lb in active_labels:
        c = COLOR[lb]

        samples = []
        for fold in model_data[lb]:
            if "_raw" not in fold:
                continue
            for item in fold["_raw"]:
                samples.append(item)
                if len(samples) >= max_samples:
                    break
            if len(samples) >= max_samples:
                break

        if not samples:
            print(f"  ⚠  No raw arrays for {lb} – skipping map plot.")
            continue

        ncols = min(4, len(samples))
        nrows = (len(samples) + ncols - 1) // ncols
        fig   = plt.figure(figsize=(5 * ncols, 4 * nrows))

        # Shared ScalarMappable for colorbar
        sm = plt.cm.ScalarMappable(cmap="YlOrRd",
                                   norm=plt.Normalize(vmin=0, vmax=1))
        sm.set_array([])

        for i, s in enumerate(samples):
            log_L      = s["log_L"]
            coords     = s["coords"]        # (N, 2): lat, lon
            true_coord = s["true_coord"]    # (lat, lon)
            land_mask  = s["land_mask"].astype(float)

            # ── RBF interpolation onto dense grid ─────────────────────────
            print(f"  [{lb}] Sample {i+1}: interpolating...", end=" ", flush=True)
            try:
                (dense_logL,
                 dense_coords,
                 dense_land,
                 (LON_grid, LAT_grid)) = interpolate_log_likelihood(
                    log_L, coords, land_mask,
                    grid_resolution=grid_resolution,
                )
            except Exception as e:
                print(f"failed ({e}) – falling back to raw grid")
                dense_logL  = log_L
                dense_coords = coords
                dense_land  = land_mask

            # ── HDR on interpolated surface ───────────────────────────────
            in_hdr, prob = get_hdr_mask(dense_logL, dense_land,
                                        level=1.0 - ALPHA)
            print(f"HDR covers {in_hdr.sum()} / {len(dense_logL)} cells "
                  f"({100*in_hdr.mean():.1f}%)")

            # ── True location index on dense grid ─────────────────────────
            true_idx_dense = int(np.argmin(
                (dense_coords[:, 0] - true_coord[0]) ** 2 +
                (dense_coords[:, 1] - true_coord[1]) ** 2
            ))
            in_flag       = "✓" if in_hdr[true_idx_dense] else "✗"
            true_rank_pct = float(np.mean(prob >= prob[true_idx_dense])) * 100

            # ── Map panel ─────────────────────────────────────────────────
            ax = fig.add_subplot(nrows, ncols, i + 1,
                                 projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.LAND,
                           facecolor="#F0EDE6", zorder=0)
            ax.add_feature(cfeature.OCEAN,
                           facecolor="#D0E8F2", zorder=0)
            ax.add_feature(cfeature.COASTLINE,
                           linewidth=0.5, zorder=1)
            ax.add_feature(cfeature.BORDERS,
                           linewidth=0.3, linestyle=":", zorder=1)

            # ── pcolormesh for filled HDR cells ───────────────────────────
            if in_hdr.sum() > 0:
                all_lats = np.unique(dense_coords[:, 0])
                all_lons = np.unique(dense_coords[:, 1])
                prob_grid = np.full((len(all_lats), len(all_lons)), np.nan)

                hdr_idx = np.where(in_hdr)[0]
                for j in hdr_idx:
                    i_lat = np.searchsorted(all_lats, dense_coords[j, 0])
                    i_lon = np.searchsorted(all_lons, dense_coords[j, 1])
                    if i_lat < len(all_lats) and i_lon < len(all_lons):
                        prob_grid[i_lat, i_lon] = (
                            prob[j] / prob[in_hdr].max()
                        )

                LON_m, LAT_m = np.meshgrid(all_lons, all_lats)
                ax.pcolormesh(LON_m, LAT_m, prob_grid,
                              cmap="YlOrRd", vmin=0, vmax=1, alpha=0.85,
                              transform=ccrs.PlateCarree(), zorder=2)

                # Contour border around HDR
                hdr_binary = (~np.isnan(prob_grid)).astype(float)
                try:
                    ax.contour(LON_m, LAT_m, hdr_binary,
                               levels=[0.5], colors=["#8B0000"],
                               linewidths=1.0,
                               transform=ccrs.PlateCarree(), zorder=3)
                except Exception:
                    pass  # contour can fail if region is too small

                # Auto-zoom to HDR bounding box
                hdr_lons = dense_coords[in_hdr, 1]
                hdr_lats = dense_coords[in_hdr, 0]
                pad = max(2.0, (hdr_lons.max() - hdr_lons.min()) * 0.2)
                ax.set_extent([
                    hdr_lons.min() - pad, hdr_lons.max() + pad,
                    hdr_lats.min() - pad, hdr_lats.max() + pad,
                ], crs=ccrs.PlateCarree())
            else:
                ax.set_extent([
                    coords[:, 1].min() - 2, coords[:, 1].max() + 2,
                    coords[:, 0].min() - 2, coords[:, 0].max() + 2,
                ], crs=ccrs.PlateCarree())

            # ── Training site markers ─────────────────────────────────────
            if site_coords is not None:
                s_lats, s_lons = zip(*site_coords)
                ax.scatter(list(s_lons), list(s_lats),
                           marker="^", s=18, color="black", alpha=0.5,
                           transform=ccrs.PlateCarree(), zorder=4)

            # ── True location star ────────────────────────────────────────
            ax.plot(true_coord[1], true_coord[0],
                    marker="*", color="dodgerblue", markersize=13,
                    markeredgecolor="white", markeredgewidth=0.8,
                    transform=ccrs.PlateCarree(), zorder=5)

            ax.set_title(
                f"Sample {i+1}  {in_flag}  top {true_rank_pct:.1f}%",
                fontsize=8,
            )

        # ── Shared colorbar ───────────────────────────────────────────────
        cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
        fig.colorbar(sm, cax=cbar_ax,
                     label="Relative probability\n(within 95% HDR)")

        # ── Legend ────────────────────────────────────────────────────────
        legend_handles = [
            Line2D([0], [0], marker="*", color="w",
                   markerfacecolor="dodgerblue", markersize=11,
                   markeredgecolor="white", label="True location"),
        ]
        if site_coords is not None:
            legend_handles.append(
                Line2D([0], [0], marker="^", color="w",
                       markerfacecolor="black", markersize=8,
                       alpha=0.5, label="Training sites")
            )
        fig.legend(handles=legend_handles, loc="lower center",
                   ncol=len(legend_handles),
                   bbox_to_anchor=(0.5, -0.01), fontsize=10)

        fig.suptitle(
            f"95% highest-density regions (RBF-interpolated) – {lb}  [{split}]",
            fontsize=13, y=1.01, color=c, fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0.02, 0.91, 1])
        path = os.path.join(
            outdir,
            f"credible_region_maps_{lb.replace(' ', '_')}_{split}.png",
        )
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {path}")

# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── 1. Load all model data ────────────────────────────────────────────────
    all_data = {}   # label → list of fold dicts
    COLOR    = {}   # label → hex color

    for cfg in MODEL_CONFIGS:
        lb = cfg["label"]
        print(f"\nLoading: {lb}  ({cfg['base_dir']})")
        folds = load_model_data(cfg)
        if folds:
            all_data[lb] = folds
            COLOR[lb]    = cfg["color"]
            print(f"  → {len(folds)} fold(s) loaded")
        else:
            print(f"  → skipped (no data)")

    # ── 2. Optionally cache to disk ───────────────────────────────────────────
    cache_path = os.path.join(OUTPUT_DIR, "model_data.pkl")
    with open(cache_path, "wb") as f:
        pickle.dump({"all_data": all_data, "COLOR": COLOR}, f)
    print(f"\nCached data → {cache_path}")

    all_data = pickle.load(open(os.path.join(OUTPUT_DIR, "model_data.pkl"), "rb"))["all_data"]
    COLOR    = pickle.load(open(os.path.join(OUTPUT_DIR, "model_data.pkl"), "rb"))["COLOR"] 

    # ── 3. Group labels by split, then plot ───────────────────────────────────
    # Collect unique splits present in configs that have data
    split_map = {}   # split → [labels]
    for cfg in MODEL_CONFIGS:
        lb = cfg["label"]
        if lb not in all_data:
            continue
        for sp in cfg["splits"]:
            split_map.setdefault(sp, [])
            if lb not in split_map[sp]:
                split_map[sp].append(lb)

    for split, active_labels in split_map.items():
        if not active_labels:
            continue

        print(f"\n── Generating plots for split: {split} ──")
        print(f"   Models: {active_labels}")

        # sub-dict for this split's models
        model_data = {lb: all_data[lb] for lb in active_labels}

        print_model_accuracies(model_data, active_labels, split)
        

        plot_roc(model_data, active_labels, COLOR, split, OUTPUT_DIR)
        plot_calibration(model_data, active_labels, COLOR, split, OUTPUT_DIR)
        plot_confusion_and_pvalue(model_data, active_labels, COLOR, split, OUTPUT_DIR)
        plot_rejection_rate_by_distance(model_data, active_labels, COLOR, split, OUTPUT_DIR)
        plot_credible_region_maps(
            model_data, active_labels, COLOR, split, OUTPUT_DIR,
            site_coords=site_coords,
            grid_resolution=0.5,
        )


    print("\nDone.")
    print_model_accuracies(model_data, active_labels, split)


if __name__ == "__main__":
    main()