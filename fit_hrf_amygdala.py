"""
ds000171 (Emotional Music): Amygdala HRF Dictionary Fitting — Multi-Run
========================================================================
Fits a dictionary of 20 HRFs to each amygdala voxel using all three runs
concatenated, with run-specific intercepts to absorb between-run baseline
differences.

Dataset details (ds000171):
  Task:     music  (positive_music, negative_music, tone)
  Subjects: sub-control01..20, sub-mdd01..19
  TR:       1.5 s  |  Volumes per run: 105  |  Runs: run-1, run-2, run-3

Requirements:
  pip install datalad openneuro-py nilearn nibabel numpy scipy matplotlib pandas

Usage:
  python fit_hrf_amygdala.py

Outputs (written to ./results/):
  amygdala_mask.nii.gz          - Bilateral amygdala ROI mask
  amygdala_best_hrf_map.nii.gz  - Per-voxel best HRF index (brain volume)
  amygdala_hrf_results.npz      - R² matrix, best HRF indices, TTP per voxel
  amygdala_hrf_distribution.png - Summary figure
"""

import sys
import subprocess
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from scipy.signal import convolve
from nilearn import datasets, image, maskers

# ─────────────────────────────────────────────
# 0. Configuration
# ─────────────────────────────────────────────
RAW_DATASET_ID   = "ds000171"
DERIV_GITHUB_URL = "https://github.com/OpenNeuroDerivatives/ds000171-fmriprep.git"

SUBJECT  = "sub-control01"
RUNS     = ["run-1", "run-2", "run-3"]   # all three runs
TASK     = "music"
TR       = 1.5
N_SCANS  = 105                           # volumes per run

HRF_NPY     = "hrf_dictionary.npy"
DATA_DIR    = Path("./data")
DERIV_DIR   = DATA_DIR / "derivatives" / "fmriprep"
RESULTS_DIR = Path("./results")

_FUNC = DERIV_DIR / SUBJECT / "func"

CONFOUND_COLS = [
    "trans_x", "trans_y", "trans_z",
    "rot_x",   "rot_y",   "rot_z",
    "framewise_displacement",
    "a_comp_cor_00", "a_comp_cor_01",
    "a_comp_cor_02", "a_comp_cor_03",
]

R2_THRESHOLD = 0.05


# ─────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────
def _bold_path(run):
    return _FUNC / (
        f"{SUBJECT}_task-{TASK}_{run}"
        "_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz"
    )

def _mask_path(run):
    return _FUNC / (
        f"{SUBJECT}_task-{TASK}_{run}"
        "_space-MNI152NLin2009cAsym_res-2_desc-brain_mask.nii.gz"
    )

def _confounds_path(run):
    return _FUNC / (
        f"{SUBJECT}_task-{TASK}_{run}"
        "_desc-confounds_timeseries.tsv"
    )

def _events_path(run):
    return (
        DATA_DIR / SUBJECT / "func" /
        f"{SUBJECT}_task-{TASK}_{run}_events.tsv"
    )

def _run_cmd(cmd, cwd=None):
    print(f"  $ {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {result.returncode}):\n"
            f"  {' '.join(str(c) for c in cmd)}"
        )

def _check_tool(name):
    import shutil
    if shutil.which(name) is None:
        print(f"\nERROR: '{name}' not found on PATH.")
        if name == "datalad":
            print("  Install the Windows bundle from https://www.datalad.org/get_datalad.html")
        sys.exit(1)


# ─────────────────────────────────────────────
# 1. Download data
# ─────────────────────────────────────────────
def download_events():
    """Download events.tsv for all runs from OpenNeuro."""
    try:
        import openneuro as on
    except ImportError:
        raise ImportError("Install with:  pip install openneuro-py")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    to_fetch = [r for r in RUNS if not _events_path(r).exists()]

    if not to_fetch:
        print("All events files already present.")
        return

    print(f"\nDownloading events files for {to_fetch} from OpenNeuro...")
    on.download(
        dataset=RAW_DATASET_ID,
        target_dir=str(DATA_DIR),
        include=[
            f"{SUBJECT}/func/{SUBJECT}_task-{TASK}_{r}_events.tsv"
            for r in to_fetch
        ],
    )


def download_derivatives():
    """
    Clone OpenNeuroDerivatives repo via DataLad and fetch only the
    BOLD, mask, and confounds files for all runs.
    """
    _check_tool("datalad")
    DERIV_DIR.mkdir(parents=True, exist_ok=True)

    all_deriv_files = [
        f for r in RUNS
        for f in [_bold_path(r), _mask_path(r), _confounds_path(r)]
    ]
    missing = [p for p in all_deriv_files
               if not p.exists() or p.stat().st_size < 1000]

    if not missing:
        print("All derivative files already present, skipping download.")
        return

    # Clone repo if needed
    if not (DERIV_DIR / ".git").exists():
        print(f"\nCloning derivatives repo into {DERIV_DIR} ...")
        _run_cmd(["datalad", "install", "--source",
                  DERIV_GITHUB_URL, str(DERIV_DIR)])
    else:
        print(f"\nDerivatives repo already cloned at {DERIV_DIR}")

    # Fetch only missing files
    print(f"\nFetching {len(missing)} missing file(s) via datalad get...")
    for p in missing:
        rel = str(p.relative_to(DERIV_DIR))
        _run_cmd(["datalad", "get", rel], cwd=str(DERIV_DIR))
        print(f"  -> {p}")

    still_missing = [p for p in all_deriv_files
                     if not p.exists() or p.stat().st_size < 1000]
    if still_missing:
        print("\nERROR: Could not retrieve:")
        for p in still_missing:
            print(f"  {p}")
        print(f"\nTip: check actual filenames with:  ls {_FUNC}")
        sys.exit(1)


# ─────────────────────────────────────────────
# 2. Build amygdala ROI mask
# ─────────────────────────────────────────────
def get_amygdala_mask():
    """
    Build a bilateral amygdala mask from the Harvard-Oxford atlas,
    resampled to the functional space of the first run.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "amygdala_mask.nii.gz"

    if out_path.exists():
        print(f"\nAmygdala mask already exists: {out_path}")
        return str(out_path)

    print("\nBuilding amygdala ROI mask from Harvard-Oxford atlas...")
    reference_img = nib.load(str(_bold_path(RUNS[0])))

    ho           = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm")
    atlas_labels = ho.labels
    label_map    = {label: idx for idx, label in enumerate(atlas_labels)}
    left_idx     = label_map.get("Left Amygdala")
    right_idx    = label_map.get("Right Amygdala")

    if left_idx is None or right_idx is None:
        available = [l for l in atlas_labels if "amygdala" in l.lower()]
        raise ValueError(f"Amygdala labels not found. Available: {available}")

    amyg_mask = image.math_img(
        f"(img == {left_idx}) | (img == {right_idx})", img=ho.maps
    )
    amyg_mask_resampled = image.resample_to_img(
        amyg_mask, reference_img, interpolation="nearest"
    )
    nib.save(amyg_mask_resampled, str(out_path))
    print(f"  Saved: {out_path}  "
          f"({int(amyg_mask_resampled.get_fdata().sum())} voxels)")
    return str(out_path)


# ─────────────────────────────────────────────
# 3. Load & concatenate data across runs
# ─────────────────────────────────────────────
def load_data(mask_path):
    """
    Load and concatenate BOLD, confounds, and events across all runs.

    Run-specific intercepts are added as separate columns in the confound
    matrix — one binary indicator column per run — so the GLM can absorb
    between-run baseline differences without contaminating the HRF estimate.

    Returns
    -------
    bold_concat   : (total_scans, n_voxels)
    confounds_concat : (total_scans, n_confounds + n_runs)
    events_concat : DataFrame with adjusted onsets relative to concatenated timeline
    masker_obj    : fitted NiftiMasker (for inverse_transform later)
    total_scans   : int
    n_voxels      : int
    """
    masker_obj = maskers.NiftiMasker(
        mask_img=mask_path,
        standardize=True,
        detrend=True,
        t_r=TR,
    )

    bold_runs      = []
    confound_runs  = []
    events_runs    = []
    scan_offset    = 0   # running total of scans seen so far

    for run_idx, run in enumerate(RUNS):
        print(f"\n  Run {run}:")

        # BOLD
        bold = masker_obj.fit_transform(str(_bold_path(run)))
        n_scans_run = bold.shape[0]
        print(f"    BOLD: {n_scans_run} scans x {bold.shape[1]} voxels")
        bold_runs.append(bold)

        # Confounds
        conf_raw       = pd.read_csv(str(_confounds_path(run)), sep="\t")
        available_cols = [c for c in CONFOUND_COLS if c in conf_raw.columns]
        conf           = conf_raw[available_cols].fillna(0).values

        # Run-specific intercept columns (one per run, binary indicator)
        run_intercepts = np.zeros((n_scans_run, len(RUNS)))
        run_intercepts[:, run_idx] = 1.0
        confound_runs.append(np.hstack([conf, run_intercepts]))

        # Events — shift onsets by the cumulative scan offset
        ev = pd.read_csv(str(_events_path(run)), sep="\t").copy()
        ev["onset"] = ev["onset"] + scan_offset * TR
        events_runs.append(ev)
        print(f"    Events: {len(ev)} trials, "
              f"types = {ev['trial_type'].unique().tolist()}")

        scan_offset += n_scans_run

    bold_concat     = np.vstack(bold_runs)
    confounds_concat = np.vstack(confound_runs)
    events_concat   = pd.concat(events_runs, ignore_index=True)
    total_scans     = bold_concat.shape[0]
    n_voxels        = bold_concat.shape[1]

    print(f"\n  Concatenated: {total_scans} scans x {n_voxels} voxels "
          f"({len(RUNS)} runs x {N_SCANS} scans)")
    return (bold_concat, confounds_concat, events_concat,
            masker_obj, total_scans, n_voxels)


# ─────────────────────────────────────────────
# 4. Build HRF regressors
# ─────────────────────────────────────────────
def build_hrf_regressors(events, total_scans):
    """
    Convolve the concatenated stimulus-onset vector with each of the 20
    HRFs, returning an (total_scans, 20) matrix of z-scored regressors.

    Because the BOLD runs are concatenated end-to-end, the onset vector
    spans the full timeline and convolution naturally handles all runs
    at once. The run-specific intercepts in the confound matrix absorb
    any between-run mean differences.
    """
    print(f"\nLoading HRF dictionary from '{HRF_NPY}'...")
    hrf_dict = np.load(HRF_NPY)
    n_hrfs, hrf_len = hrf_dict.shape
    print(f"  {n_hrfs} HRFs x {hrf_len} bins  "
          f"(window = {hrf_len * TR:.1f}s at TR={TR}s)")

    onset_vector = np.zeros(total_scans)
    for onset in events["onset"].values:
        idx = int(round(onset / TR))
        if 0 <= idx < total_scans:
            onset_vector[idx] = 1

    regressors = np.zeros((total_scans, n_hrfs))
    for i, hrf in enumerate(hrf_dict):
        conv = convolve(onset_vector, hrf, mode="full")[:total_scans]
        std  = conv.std()
        regressors[:, i] = (conv - conv.mean()) / std if std > 0 else conv

    return regressors, hrf_dict


# ─────────────────────────────────────────────
# 5. Fit GLM for each HRF candidate
# ─────────────────────────────────────────────
def fit_hrf_glm(bold_data, regressors, confounds, total_scans, n_voxels):
    """
    For each of the 20 HRF regressors, fit an OLS model
    (HRF + confounds + run intercepts) and record R² per voxel.
    Returns r2_matrix of shape (n_hrfs, n_voxels).

    Note: run intercepts are already included as columns in `confounds`,
    so no separate global intercept column is added here.
    """
    n_hrfs    = regressors.shape[1]
    r2_matrix = np.zeros((n_hrfs, n_voxels))

    ss_tot = ((bold_data - bold_data.mean(axis=0)) ** 2).sum(axis=0)
    ss_tot = np.where(ss_tot == 0, np.nan, ss_tot)

    print(f"\nFitting {n_hrfs} HRF models across {n_voxels} voxels "
          f"({total_scans} concatenated scans)...")
    for i in range(n_hrfs):
        X = np.hstack([regressors[:, i:i+1], confounds])
        betas, _, _, _ = np.linalg.lstsq(X, bold_data, rcond=None)
        predicted = X @ betas
        ss_res    = ((bold_data - predicted) ** 2).sum(axis=0)
        r2_matrix[i] = np.where(np.isnan(ss_tot), 0.0, 1 - ss_res / ss_tot)
        if (i + 1) % 5 == 0 or i == n_hrfs - 1:
            print(f"  HRF {i+1:2d}/{n_hrfs} done")

    return r2_matrix


# ─────────────────────────────────────────────
# 6. Summarise results
# ─────────────────────────────────────────────
def summarise_results(r2_matrix, hrf_dict, masker_obj):
    best_hrf_idx  = np.argmax(r2_matrix, axis=0)
    best_r2       = r2_matrix.max(axis=0)
    peak_bins     = np.argmax(hrf_dict, axis=1)
    peak_times    = peak_bins * TR
    ttp_per_voxel = peak_times[best_hrf_idx]

    np.savez(
        RESULTS_DIR / "amygdala_hrf_results.npz",
        r2_matrix=r2_matrix,
        best_hrf_idx=best_hrf_idx,
        best_r2=best_r2,
        ttp_per_voxel=ttp_per_voxel,
        peak_times=peak_times,
    )
    print(f"\nNumerical results  -> {RESULTS_DIR / 'amygdala_hrf_results.npz'}")

    best_hrf_img = masker_obj.inverse_transform(best_hrf_idx.astype(float))
    nib.save(best_hrf_img, str(RESULTS_DIR / "amygdala_best_hrf_map.nii.gz"))
    print(f"Best-HRF brain map -> {RESULTS_DIR / 'amygdala_best_hrf_map.nii.gz'}")

    return best_hrf_idx, best_r2, ttp_per_voxel, peak_times


# ─────────────────────────────────────────────
# 7. Plot results
# ─────────────────────────────────────────────
def plot_results(hrf_dict, r2_matrix, best_hrf_idx,
                 best_r2, ttp_per_voxel, peak_times):
    mask   = best_r2 >= R2_THRESHOLD
    n_pass = mask.sum()
    print(f"\n{n_pass} / {len(best_r2)} voxels pass R2 >= {R2_THRESHOLD}.")

    time_axis    = np.arange(hrf_dict.shape[1]) * TR
    runs_label   = ", ".join(RUNS)

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(
        f"Amygdala HRF Dictionary Fit  -  {SUBJECT}  ({TASK} task, "
        f"runs: {runs_label})\n"
        f"(voxels shown: R2 >= {R2_THRESHOLD}, n={n_pass})",
        fontsize=13, y=0.98,
    )
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.32)

    # Panel 1: HRF dictionary
    ax1 = fig.add_subplot(gs[0, 0])
    peak_bin_arr = np.argmax(hrf_dict, axis=1)
    colors       = {2: "#7F77DD", 3: "#1D9E75", 4: "#D85A30"}
    legend_added = set()
    for i, hrf in enumerate(hrf_dict):
        pb    = int(peak_bin_arr[i])
        col   = colors.get(pb, "#888780")
        label = f"Peak at {pb * TR:.1f}s" if pb not in legend_added else None
        ax1.plot(time_axis, hrf, color=col, alpha=0.7, linewidth=1.4,
                 label=label)
        legend_added.add(pb)
    ax1.axhline(0, color="gray", linewidth=0.6, linestyle="--")
    ax1.set_xlabel("Time post-stimulus (s)")
    ax1.set_ylabel("Normalized amplitude")
    ax1.set_title("HRF dictionary (20 basis functions)")
    ax1.legend(fontsize=9, loc="upper right")

    # Panel 2: best-fit HRF index
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(best_hrf_idx[mask], bins=np.arange(-0.5, 20.5, 1),
             color="#7F77DD", edgecolor="white", linewidth=0.5)
    ax2.set_xlabel("HRF index (0 - 19)")
    ax2.set_ylabel("Number of voxels")
    ax2.set_title("Best-fitting HRF per voxel")
    ax2.set_xticks(range(0, 20, 2))

    # Panel 3: time-to-peak distribution
    ax3 = fig.add_subplot(gs[1, 0])
    bins = np.arange(peak_times.min() - TR / 2, peak_times.max() + TR, TR)
    ax3.hist(ttp_per_voxel[mask], bins=bins,
             color="#1D9E75", edgecolor="white", linewidth=0.5)
    ax3.set_xlabel("Time to peak (s)")
    ax3.set_ylabel("Number of voxels")
    ax3.set_title("HRF time-to-peak distribution")

    # Panel 4: R² distribution
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.hist(best_r2, bins=40, color="#D85A30",
             edgecolor="white", linewidth=0.5)
    ax4.axvline(R2_THRESHOLD, color="black", linewidth=1.2, linestyle="--",
                label=f"R2 = {R2_THRESHOLD} threshold")
    ax4.set_xlabel("R2 (best-fitting HRF)")
    ax4.set_ylabel("Number of voxels")
    ax4.set_title("Goodness of fit per voxel")
    ax4.legend(fontsize=9)

    out_path = RESULTS_DIR / "amygdala_hrf_distribution.png"
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved -> {out_path}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    # 1. Events from OpenNeuro
    download_events()

    # 2. fMRIPrep derivatives from OpenNeuroDerivatives via DataLad
    download_derivatives()

    # 3. Amygdala mask
    mask_path = get_amygdala_mask()

    # 4. Load and concatenate BOLD + confounds + events across all runs
    print("\nLoading data across all runs...")
    (bold_data, confounds, events,
     masker_obj, total_scans, n_voxels) = load_data(mask_path)

    # 5. Build HRF regressors on the concatenated timeline
    regressors, hrf_dict = build_hrf_regressors(events, total_scans)

    # 6. Fit GLM
    r2_matrix = fit_hrf_glm(
        bold_data, regressors, confounds, total_scans, n_voxels
    )

    # 7. Summarise
    best_hrf_idx, best_r2, ttp_per_voxel, peak_times = summarise_results(
        r2_matrix, hrf_dict, masker_obj
    )

    # 8. Plot
    plot_results(hrf_dict, r2_matrix, best_hrf_idx,
                 best_r2, ttp_per_voxel, peak_times)

    print("\nDone. All results written to ./results/")


if __name__ == "__main__":
    main()
