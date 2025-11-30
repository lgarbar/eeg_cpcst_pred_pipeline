import pandas as pd
import numpy as np
from glob import glob
from scipy.signal import detrend
import argparse
from pathlib import Path
from CrashRepair import CrashRepair
import matplotlib.pyplot as plt
import os

def zscale(series):
    return (series - series.mean()) / series.std()

def get_ursi(filpath:str):
    fname = filpath.split('/')[-1]
    ursi = fname.split('_')[0].split('-')[-1]
    return(ursi)

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--zscale_vectors", action="store_true", required=False)
    parser.add_argument("--detrend_vectors", action="store_true", required=False)
    parser.add_argument("--verbose", type=bool, default=True)
    return parser.parse_args()

def compute_velocity(df, target_col):
    df[f"{target_col}_vel"] = df[target_col].diff().fillna(0) * df['flip_time'].diff().fillna(0) * 1000

def resample_data(data, target_frequency=30):
    new_time_index = np.arange(data['flip_time'].iloc[0], data['flip_time'].iloc[-1], 1.0 / target_frequency)
    resampled_data = pd.DataFrame({
        'flip_time': new_time_index,
        'stim_pos': np.interp(new_time_index, data['flip_time'], data['stim_pos']),
        'user_pos': np.interp(new_time_index, data['flip_time'], data['user_pos'])
    })
    return resampled_data

def process_file(file_path, output_path, detrend_vectors, zscale_vectors, verbose):
    df = pd.read_csv(file_path)
    ursi = get_ursi(str(file_path))
    
    if verbose:
        if any(ursi in file for file in os.listdir(output_path)):
            print(f"{ursi}'s data has already been reprocessed")
            return

    crash_count = df.crash_count.max()
    with open("crash_count.csv", "a") as f:
        f.write(f"{ursi},{crash_count}\n")

    df.user_pos = df.user_pos * -1
    cr = CrashRepair(df)
    cr.set_target_max_position()
    repaired_df = cr.repair_tracking()

    if df.crash_count.max() > 0:
        fig = cr.plot_repair(repaired_df, segment_index=0)
        if fig is not None:
            fig.savefig(output_path / file_path.name.replace(".csv", "_repaired.png"))
            plt.close()
        else:
            print("No crash report generated")

    df = repaired_df
    df = resample_data(df)
    df["tracking"] = df.user_pos - df.stim_pos
    df["covary"] = np.abs(df.user_pos) - np.abs(df.stim_pos)
    df["abs_tracking"] = np.abs(df.tracking)
    df["abs_covary"] = np.abs(df.covary)

    for col in ["user_pos", "stim_pos", "tracking"]:
        compute_velocity(df, col)

    if detrend_vectors:
        for col in df.columns:
            if col != "flip_time":
                df[col] = detrend(df[col])

    if zscale_vectors:
        for col in df.columns:
            if col != "flip_time":
                df[col] = zscale(df[col])
    
    filename = file_path.name.replace(".csv", "")
    if detrend_vectors:
        filename += "_detrend"
    if zscale_vectors:
        filename += "_zscale"
    filename += ".csv"
    
    df.user_pos = df.user_pos * -1
    df.to_csv(output_path / filename, index=False)

def main():
    args = parse_arguments()
    base_path = Path(args.base_path)
    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    for file_path in base_path.glob("*CPT*.csv"):
        print(file_path)
        process_file(file_path, output_path, args.detrend_vectors, args.zscale_vectors, args.verbose)

if __name__ == "__main__":
    main()
