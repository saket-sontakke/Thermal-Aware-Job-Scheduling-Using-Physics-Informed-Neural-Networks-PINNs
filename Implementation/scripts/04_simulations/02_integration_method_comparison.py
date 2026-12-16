"""
===============================================================================
Script Name: 02_integration_method_comparison.py
Description: Compares numerical integration schemes (Forward Euler vs. 
             fourth-order Runge-Kutta) for the ThermalODE two-mass ODE model.
             For each job trace, the script simulates the temperature evolution
             using both methods, measures wall-clock time, and records the
             maximum and mean absolute differences between the resulting
             die temperatures. Aggregated results are saved to CSV and JSON.
===============================================================================
"""

import sys
import time
import warnings
import json
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd
from numba import njit
from tqdm import tqdm
import concurrent.futures

# --- 1. CONFIGURATION ---
warnings.filterwarnings('ignore')

# Directories
INPUT_DIR = Path(r'C:\Users\Saket Sontakke\Documents\PROJECTS\Capstone\Implementation\data\mit-supercloud-dataset\labelled_jobs_single_gpu_csv')
OUTPUT_BASE_DIR = Path(r'C:\Users\Saket Sontakke\Documents\PROJECTS\Capstone\Implementation\scripts\outputs\04_simulations\integration_method_comparison')

# Simulation constants
AMBIENT_TEMP_C = 30.0
COOLING_EFFICIENCY_PCT = 100.0
DT = 0.11
IDLE_POWER = 25.0

# Physics parameters (identical to the calibrated ThermalODE model)
_cooling_mult = COOLING_EFFICIENCY_PCT / 100.0
PHYSICS_PARAMS = {
    "C_die_0": 8.9324045, "C_die_1": 8.8706836,
    "C_sink_0": 4713.588, "C_sink_1": 4831.154,
    "R_paste_0": 0.03658, "R_paste_1": 0.03357,
    "k01": 0.01670, "k10": 0.00283,
    "q0": -8.92023, "q1": -8.94283,
    "h_base_0": 3.97913 * _cooling_mult,
    "h_base_1": 4.76174 * _cooling_mult,
    "h_active_0": 20.9114 * _cooling_mult,
    "h_active_1": 19.8178 * _cooling_mult,
    "T_thresh_0": 70.2506, "T_thresh_1": 67.5134,
    "beta_0": 1.66880, "beta_1": 1.33509,
}

# Pre‑computed inverses for speed
INV_C_die_0 = 1.0 / PHYSICS_PARAMS["C_die_0"]
INV_C_die_1 = 1.0 / PHYSICS_PARAMS["C_die_1"]
INV_C_sink_0 = 1.0 / PHYSICS_PARAMS["C_sink_0"]
INV_C_sink_1 = 1.0 / PHYSICS_PARAMS["C_sink_1"]
INV_R_paste_0 = 1.0 / PHYSICS_PARAMS["R_paste_0"]
INV_R_paste_1 = 1.0 / PHYSICS_PARAMS["R_paste_1"]

PARAMS_TUPLE = (
    DT, INV_C_die_0, INV_C_die_1,
    INV_C_sink_0, INV_C_sink_1, INV_R_paste_0,
    INV_R_paste_1, PHYSICS_PARAMS["k01"], PHYSICS_PARAMS["k10"],
    PHYSICS_PARAMS["q0"], PHYSICS_PARAMS["q1"],
    PHYSICS_PARAMS["h_base_0"], PHYSICS_PARAMS["h_base_1"],
    PHYSICS_PARAMS["h_active_0"], PHYSICS_PARAMS["h_active_1"],
    PHYSICS_PARAMS["T_thresh_0"], PHYSICS_PARAMS["T_thresh_1"],
    PHYSICS_PARAMS["beta_0"], PHYSICS_PARAMS["beta_1"]
)


# --- 2. NUMBA JIT PHYSICS FUNCTIONS ---

@njit(cache=True)
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@njit(cache=True)
def compute_derivatives(T_die, T_sink, P_draw, T_amb, params):
    """Returns dT_die and dT_sink for one node (two GPUs)."""
    (DT, inv_C_d0, inv_C_d1, inv_C_s0, inv_C_s1, inv_R_p0, inv_R_p1,
     k01, k10, q0, q1, h_base_0, h_base_1, h_active_0, h_active_1,
     T_thresh_0, T_thresh_1, beta_0, beta_1) = params

    t_d0, t_d1 = T_die[0], T_die[1]
    t_s0, t_s1 = T_sink[0], T_sink[1]
    p0, p1 = P_draw[0], P_draw[1]

    # Dynamic cooling coefficients
    h0 = h_base_0 + h_active_0 * sigmoid(beta_0 * (t_d0 - T_thresh_0))
    h1 = h_base_1 + h_active_1 * sigmoid(beta_1 * (t_d1 - T_thresh_1))

    # GPU 0 derivatives
    dT0_die = (p0 - (t_d0 - t_s0) * inv_R_p0) * inv_C_d0
    dT0_sink = ((t_d0 - t_s0) * inv_R_p0 + k01 * p1 - h0 * (t_s0 - T_amb) + q0) * inv_C_s0

    # GPU 1 derivatives
    dT1_die = (p1 - (t_d1 - t_s1) * inv_R_p1) * inv_C_d1
    dT1_sink = ((t_d1 - t_s1) * inv_R_p1 + k10 * p0 - h1 * (t_s1 - T_amb) + q1) * inv_C_s1

    dT_die = np.array([dT0_die, dT1_die])
    dT_sink = np.array([dT0_sink, dT1_sink])
    return dT_die, dT_sink


@njit(cache=True)
def euler_step(T_die, T_sink, P_draw, T_amb, params):
    dT_die, dT_sink = compute_derivatives(T_die, T_sink, P_draw, T_amb, params)
    T_die_new = T_die + DT * dT_die
    T_sink_new = T_sink + DT * dT_sink
    return T_die_new, T_sink_new


@njit(cache=True)
def rk4_step(T_die, T_sink, P_draw, T_amb, params):
    """Fourth-order Runge-Kutta integration."""
    # k1
    k1_die, k1_sink = compute_derivatives(T_die, T_sink, P_draw, T_amb, params)
    # k2
    T_die_temp = T_die + 0.5 * DT * k1_die
    T_sink_temp = T_sink + 0.5 * DT * k1_sink
    k2_die, k2_sink = compute_derivatives(T_die_temp, T_sink_temp, P_draw, T_amb, params)
    # k3
    T_die_temp = T_die + 0.5 * DT * k2_die
    T_sink_temp = T_sink + 0.5 * DT * k2_sink
    k3_die, k3_sink = compute_derivatives(T_die_temp, T_sink_temp, P_draw, T_amb, params)
    # k4
    T_die_temp = T_die + DT * k3_die
    T_sink_temp = T_sink + DT * k3_sink
    k4_die, k4_sink = compute_derivatives(T_die_temp, T_sink_temp, P_draw, T_amb, params)

    T_die_new = T_die + (DT / 6.0) * (k1_die + 2*k2_die + 2*k3_die + k4_die)
    T_sink_new = T_sink + (DT / 6.0) * (k1_sink + 2*k2_sink + 2*k3_sink + k4_sink)
    return T_die_new, T_sink_new


# --- 3. WORKER FUNCTION FOR ONE FILE ---

def process_single_file(file_path, output_dir):
    """
    Simulates the ODE for a single job trace using both Euler and RK4.
    Returns a dict with timing and difference metrics.
    """
    job_id = file_path.stem

    # Read CSV
    df = pd.read_csv(file_path)
    gpu0_power = df[df['gpu_index'] == 0]['power_draw_W'].values.astype(np.float64)
    gpu1_power = df[df['gpu_index'] == 1]['power_draw_W'].values.astype(np.float64)

    # Determine number of GPUs used
    if len(gpu0_power) > 0 and len(gpu1_power) > 0:
        req_gpus = 2
        trace_len = min(len(gpu0_power), len(gpu1_power))
        gpu0_power = gpu0_power[:trace_len]
        gpu1_power = gpu1_power[:trace_len]
    elif len(gpu0_power) > 0:
        req_gpus = 1
        trace_len = len(gpu0_power)
        gpu1_power = np.full(trace_len, IDLE_POWER)  # idle neighbour
    else:
        req_gpus = 1
        trace_len = len(gpu1_power)
        gpu0_power = np.full(trace_len, IDLE_POWER)

    # Initial conditions
    T_die_init = np.array([AMBIENT_TEMP_C, AMBIENT_TEMP_C])
    T_sink_init = np.array([AMBIENT_TEMP_C, AMBIENT_TEMP_C])

    # --- Euler simulation ---
    T_die_euler = T_die_init.copy()
    T_sink_euler = T_sink_init.copy()
    start_euler = time.perf_counter()
    for t in range(trace_len):
        P = np.array([gpu0_power[t], gpu1_power[t]])
        T_die_euler, T_sink_euler = euler_step(T_die_euler, T_sink_euler, P, AMBIENT_TEMP_C, PARAMS_TUPLE)
    time_euler = time.perf_counter() - start_euler

    # --- RK4 simulation ---
    T_die_rk4 = T_die_init.copy()
    T_sink_rk4 = T_sink_init.copy()
    start_rk4 = time.perf_counter()
    for t in range(trace_len):
        P = np.array([gpu0_power[t], gpu1_power[t]])
        T_die_rk4, T_sink_rk4 = rk4_step(T_die_rk4, T_sink_rk4, P, AMBIENT_TEMP_C, PARAMS_TUPLE)
    time_rk4 = time.perf_counter() - start_rk4

    # --- Difference metrics (die temperatures only) ---
    diff_gpu0 = np.abs(T_die_euler[0] - T_die_rk4[0])
    diff_gpu1 = np.abs(T_die_euler[1] - T_die_rk4[1])

    max_diff_gpu0 = float(np.max(diff_gpu0))
    mean_diff_gpu0 = float(np.mean(diff_gpu0))
    max_diff_gpu1 = float(np.max(diff_gpu1))
    mean_diff_gpu1 = float(np.mean(diff_gpu1))

    result = {
        'job_id': job_id,
        'requested_gpus': req_gpus,
        'trace_length': trace_len,
        'euler_time_sec': time_euler,
        'rk4_time_sec': time_rk4,
        'max_diff_gpu0_C': max_diff_gpu0,
        'mean_diff_gpu0_C': mean_diff_gpu0,
        'max_diff_gpu1_C': max_diff_gpu1,
        'mean_diff_gpu1_C': mean_diff_gpu1,
    }
    return result


# --- 4. MAIN EXECUTION ---

def main():
    script_path = Path(__file__).resolve()
    script_name = script_path.stem

    # Output directories
    output_dir = OUTPUT_BASE_DIR / f"{script_name}_output"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Dual logging
    log_path = output_dir / f"{script_name}_terminal_output.txt"
    terminal = sys.stdout
    sys.stdout = DualLogger(log_path)

    start_time = time.perf_counter()
    print("=" * 70)
    print(f"--- STARTING: {script_name.upper()} ---")
    print("=" * 70)
    print(f"Input directory : {INPUT_DIR}")
    print(f"Output directory: {output_dir}")

    # Discover CSV files
    csv_files = sorted(INPUT_DIR.glob("*.csv"))
    if not csv_files:
        print("[ERROR] No CSV files found in input directory.")
        sys.stdout = terminal
        return

    total_files = len(csv_files)
    print(f"Found {total_files} job trace files.\n")

    # Process files (sequential is fine; each file is fast)
    results = []
    for file_path in tqdm(csv_files, desc="Processing", unit="file"):
        try:
            res = process_single_file(file_path, output_dir)
            results.append(res)
        except Exception as e:
            tqdm.write(f"[ERROR] Failed on {file_path.name}: {e}")

    # Save individual results to CSV
    results_df = pd.DataFrame(results)
    csv_path = output_dir / f"{script_name}_results.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"\nIndividual results saved to: {csv_path}")

    # Aggregate summary
    if results:
        avg_euler_time = np.mean([r['euler_time_sec'] for r in results])
        avg_rk4_time = np.mean([r['rk4_time_sec'] for r in results])
        speed_ratio = avg_rk4_time / avg_euler_time if avg_euler_time > 0 else float('inf')
        avg_max_diff = np.mean([max(r['max_diff_gpu0_C'], r['max_diff_gpu1_C']) for r in results])
        avg_mean_diff = np.mean([max(r['mean_diff_gpu0_C'], r['mean_diff_gpu1_C']) for r in results])

        summary = {
            'total_files': total_files,
            'avg_euler_time_sec': avg_euler_time,
            'avg_rk4_time_sec': avg_rk4_time,
            'speed_ratio_rk4_over_euler': speed_ratio,
            'avg_max_temp_diff_C': avg_max_diff,
            'avg_mean_temp_diff_C': avg_mean_diff,
        }

        summary_path = output_dir / f"{script_name}_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=4)
        print(f"Summary saved to: {summary_path}")

        # Print summary
        print("\n--- AGGREGATE SUMMARY ---")
        print(f"Average Euler time per job : {avg_euler_time:.6f} s")
        print(f"Average RK4 time per job   : {avg_rk4_time:.6f} s")
        print(f"Speed ratio (RK4 / Euler)  : {speed_ratio:.2f}x")
        print(f"Average max die temp diff  : {avg_max_diff:.6f} °C")
        print(f"Average mean die temp diff : {avg_mean_diff:.6f} °C")
    else:
        print("No successful results to summarise.")

    end_time = time.perf_counter()
    elapsed = str(timedelta(seconds=int(end_time - start_time)))
    print(f"\nTotal execution time: {elapsed}")
    print("=" * 70)

    sys.stdout = terminal


class DualLogger:
    """Intercepts print statements and routes them to both terminal and a text file."""
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


if __name__ == "__main__":
    main()