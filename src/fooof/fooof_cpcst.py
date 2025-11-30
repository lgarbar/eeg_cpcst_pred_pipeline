import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import glob
import subprocess
from datetime import date
import mne
import statsmodels.formula.api as smf
import seaborn as sns
from itertools import chain
from collections import Counter
from scipy.signal import welch

from pathlib import Path

# Import the parameterization model objects
from fooof import FOOOF, FOOOFGroup

# Import useful parameterization related utilities and plot functions
from fooof.bands import Bands
from fooof.analysis import get_band_peak_fg
from fooof.utils import trim_spectrum
from fooof.utils.data import subsample_spectra
from fooof.sim.gen import gen_aperiodic
from fooof.data import FOOOFSettings
from fooof.plts.templates import plot_hist
from fooof.plts.spectra import plot_spectra
from fooof.plts.periodic import plot_peak_fits, plot_peak_params
from fooof.plts.aperiodic import plot_aperiodic_params, plot_aperiodic_fits

# Import functions to examine frequency-by-frequency error of model fits
from fooof.analysis.error import compute_pointwise_error_fm, compute_pointwise_error_fg

# Import helper utility to access data
from fooof.utils.download import fetch_fooof_data

# UTILS
freq_bands = {
    'Delta': (1, 4),
    'Theta': (4, 8),
    'Alpha': (8, 12),
    'Beta': (12, 30),
    'Gamma': (30, 100)
}

def remove_outliers_zscore(df, columns=None, z_thresh=3):
    mask = np.ones(len(df), dtype=bool)
    if columns is None:
        columns = df.columns
    for col in columns:
        z_scores = (df[col] - df[col].mean()) / df[col].std()
        mask &= (np.abs(z_scores) < z_thresh)
    return df[mask]

def estimate_fs(time_array):
    time_array = np.asarray(time_array)
    dt = np.diff(time_array)
    mean_dt = np.mean(dt)
    fs_est = 1 / mean_dt
    
    # Round to nearest multiple of 5
    fs_rounded = int(np.round(fs_est / 5) * 5)
    
    return fs_rounded

fmt_pval = lambda t, p: f'{t}***' if p < 0.001 else f'{t}**' if p < 0.01 else f'{t}*' if p < 0.05 else f'{t}'

def band_label(freq):
    for band, (fmin, fmax) in freq_bands.items():
        if fmin <= freq < fmax:
            return band
    return 'Unknown'

# ANALYSIS
today = date.today()
formatted_date = f"{today.month}_{today.day}_{today.year}"

data_dirs = '/Users/danielgarcia-barnett/Desktop/Coding/flow_state/data/'
raw_cpcst_dirs = os.path.join(data_dirs, 'raw/raw_cpt_data')

proc_data_dirs = '/Users/danielgarcia-barnett/Desktop/Coding/flow_state/data/processed'
proc_output_path = os.path.join(proc_data_dirs, f'proc_cpcst_data_{formatted_date}')
os.makedirs(proc_output_path, exist_ok=True)

reproc_cpcst_script = '/Users/danielgarcia-barnett/Desktop/Coding/flow_state/src/IRT_extraction/reproc_cpCST.py'
subprocess.run(['python', reproc_cpcst_script, '--base_path', raw_cpcst_dirs, '--output_path', proc_output_path])

irt_output_path = os.path.join(proc_data_dirs, f'irt_data_{formatted_date}')
os.makedirs(irt_output_path, exist_ok=True)

irt_cpcst_script = '/Users/danielgarcia-barnett/Desktop/Coding/flow_state/src/IRT_extraction/compute_irt_parallel.jl'
subprocess.run(['julia', irt_cpcst_script, proc_output_path, irt_output_path])

cpCST_feature_files = glob.glob(os.path.join(irt_output_path, '*.csv'))
raw_cpCST_files = glob.glob(os.path.join(raw_cpcst_dirs, '*.csv'))

behavior_data_dict = {}
outlier_keys = []

for file in cpCST_feature_files:
    ptp = file.split('/')[-1].split('_')[0].split('-')[-1]
    feature_df = pd.read_csv(file)
    raw_df = pd.read_csv([file for file in raw_cpCST_files if ptp in file][0])
    crash_num = raw_df['crash_count'].max()

    if np.abs(feature_df['irt'].mean()) < 3 and crash_num < 3 and np.abs(np.max(feature_df['irt'])) < 5:
        feature_df['time'] = feature_df['flip_time']
        behavior_data_dict[ptp] = feature_df[['tracking', 'covary', 'abs_tracking', 'abs_covary', 
                                              'user_pos_vel', 'stim_pos_vel', 'tracking_vel', 
                                              'irt']].mean()
    else:
        outlier_keys.append(ptp)

cpCST_df = pd.DataFrame(behavior_data_dict).T
cpCST_df = remove_outliers_zscore(cpCST_df)

eeg_data_dirs = '/Users/danielgarcia-barnett/Desktop/Coding/flow_state/data/raw/cpcst_eeg'
eeg_files = glob.glob(os.path.join(eeg_data_dirs, '*.edf'))
annot_files = glob.glob(os.path.join(eeg_data_dirs, '*events.tsv'))

eeg_data_dict = {}
annot_data_dict = {}
eeg_channels = []
for ptp in cpCST_df.index.values:
    eeg_cand = [file for file in eeg_files if ptp in file]
    if len(eeg_cand) == 0:
        continue
    eeg_fname = eeg_cand[0]
    annot_fname = [file for file in annot_files if ptp in file][0]
    annot_df = pd.read_csv(annot_fname, sep='\t')
    annot_data_dict[ptp] = annot_df

    eeg_obj = mne.io.read_raw(eeg_fname)
    eeg_df = eeg_obj.to_data_frame()
    onset_ind, offset_ind = annot_df[annot_df['trial_type'].str.contains('Onset')]['sample'].values[0], annot_df[annot_df['trial_type'].str.contains('Ended')]['sample'].values[0]
    eeg_df = eeg_df.loc[onset_ind:offset_ind].reset_index(drop=True)
    eeg_df['time'] = eeg_df['time'] - eeg_df.loc[0, 'time']
    eeg_channels += [ch for ch in eeg_df.columns if 'time' not in ch and ch not in eeg_channels]
    
    eeg_df['bad'] = 0
    fs = estimate_fs(eeg_df['time'])
    for ind in annot_df.index:
        duration = annot_df.loc[ind, 'duration']
        start_idx = annot_df.loc[ind, 'sample']
        end_idx = start_idx + int(duration*fs)

    eeg_df.loc[start_idx:end_idx, 'bad'] = 1

    available_channels = [col for col in eeg_df.columns if col in ['F3', 'C3', 'O1', 'bad', 'time']]
    eeg_df = eeg_df[available_channels]

    eeg_clean = eeg_df.copy()
    bad_mask = eeg_clean['bad'] == 1
    eeg_clean.loc[bad_mask, eeg_clean.columns != 'bad'] = np.nan

    eeg_clean.interpolate(method='linear', axis=0, inplace=True)

    eeg_clean.fillna(method='bfill', inplace=True)
    eeg_clean.fillna(method='ffill', inplace=True)

    eeg_data_dict[ptp] = eeg_clean

channels = ['F3', 'C3', 'O1']
features_dict = {}

for ptp, eeg_df in eeg_data_dict.items():
    features_dict[ptp] = {}
    fs = estimate_fs(eeg_df['time'].values)
    for col in channels:
        if col not in eeg_df.columns:
            features_dict[ptp][f'{col}_beta'] = np.nan
            features_dict[ptp][f'{col}_offset'] = np.nan
            features_dict[ptp][f'{col}_peak_Hz'] = np.nan
            continue
        signal = eeg_df[col].values
        freqs, psd = welch(signal, fs=fs, nperseg=fs*2)
        fm = FOOOF(peak_width_limits=[1, 8], max_n_peaks=6, min_peak_height=0.1)
        fm.fit(freqs, psd, [3, 40])
        # fm.report(freqs, psd, [3, 40])
        beta = fm.aperiodic_params_[1]
        offset = fm.aperiodic_params_[0]
        peaks = fm.peak_params_
        peak_Hz = peaks[:, 0].tolist() if len(peaks) > 0 else []
        features_dict[ptp][f'{col}_beta'] = beta
        features_dict[ptp][f'{col}_offset'] = offset
        features_dict[ptp][f'{col}_peak_Hz'] = peak_Hz

features_df = pd.DataFrame.from_dict(features_dict, orient='index')

merged_df = pd.concat([cpCST_df, features_df], axis=1)

fooof_beta_features = [col for col in features_df.columns if 'beta' in col]
behav_features = cpCST_df.columns
sig_channel = []

for dep in behav_features:
    for ind in fooof_beta_features:
        model = smf.ols(f'{dep} ~ {ind}', data=merged_df).fit()
        t, p = np.round(model.tvalues[ind], 3), model.pvalues[ind]
        if p < 0.05:
            t_fmt = fmt_pval(t, p)
            sig_channel.append(ind)
            print(f'{dep} ~ {ind}: t={t_fmt}, p={np.round(p, 3)}')

channels = ['F3', 'C3', 'O1']
band_order = ['Delta', 'Theta', 'Alpha', 'Beta', 'Gamma']

fig, axes = plt.subplots(1, len(channels), figsize=(15, 5), sharey=True)

for ax, ch in zip(axes, channels):
    col_names = [col for col in merged_df if f'{ch}_peak' in col]
    all_peaks = []
    for col in col_names:
        for val in merged_df[col]:
            if isinstance(val, list):
                all_peaks.extend(val)
            elif not pd.isna(val):
                all_peaks.append(val)

    bands = [band_label(f) for f in all_peaks]
    counts = Counter(bands)
    counts_ordered = [counts.get(band, 0) for band in band_order]

    ax.bar(band_order, counts_ordered, color='skyblue')
    ax.set_title(f'{ch} peak counts')
    ax.set_xlabel('Frequency band')
    if ax is axes[0]:
        ax.set_ylabel('Number of peaks')

plt.tight_layout()
plt.show()
