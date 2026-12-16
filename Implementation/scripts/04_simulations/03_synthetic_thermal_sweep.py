"""
===============================================================================
Script Name: 03_synthetic_thermal_sweep.py
Description: Controlled thermal sweep of the STANDARD (FCFS) and THERMAL-AWARE
             schedulers on a synthetic 1000-job workload.

             Sweep A (fixed 8 nodes):  cooling in {100, 80, 60, 40, 20} %
             Sweep B (fixed cooling):  nodes   in {2, 4, 8, 16, 32, 64, 128, 256}
                                       at BOTH 20 % and 100 % cooling.

             Workload per cell: 1000 jobs, 300 W per GPU (= 600 W per node),
             300 s nominal execution, 330 s interarrival, 30 s gap, no jitter.

             Outputs:
               01_cooling_sweep.csv           -- 8 nodes, 5 rows (100 -> 20 %)
               02_node_sweep_20pct.csv        -- 2..256 nodes, 8 rows
               03_node_sweep_100pct.csv       -- 2..256 nodes, 8 rows
               04_all_cells.csv               -- flat per-mode table (38 rows)
               05_deltas.csv                  -- TA - FCFS per cell (19 rows)
               06_per_node_peaks.csv          -- long format per (cell, mode, node)
               metadata.json                  -- full config + aggregates
===============================================================================
"""

import sys
import time
import json
import math
import pickle
import warnings
from pathlib import Path
from datetime import timedelta
from collections import deque, OrderedDict

import numpy as np
from tqdm import tqdm
from numba import njit

warnings.filterwarnings('ignore')


# =============================================================================
# 1. CONFIGURATION
# =============================================================================
class Config:
    # --- Sweep A: cooling sweep at fixed 8 nodes (descending order) ---
    COOLING_SWEEP_VALUES  = [100, 80, 60, 40, 20]
    COOLING_SWEEP_NODES   = 8

    # --- Sweep B: node sweep at 20 % and 100 % cooling (ascending order) ---
    NODE_SWEEP_VALUES     = [2, 4, 8, 16, 32, 64, 128, 256]
    NODE_SWEEP_COOLING    = [20, 100]

    # --- Workload (identical in every cell) ---
    N_JOBS         = 1000
    POWER_W        = 300.0        # per GPU (2 GPUs per node => 600 W per node)
    JOB_DURATION_S = 300.0        # nominal execution time
    INTERARRIVAL_S = 330.0        # 300 s work + 30 s gap
    JITTER_S       = 0.0
    REQ_GPUS       = 2            # full node
    RNG_SEED       = 42

    # --- Environment ---
    AMBIENT_TEMP_C = 30

    # --- Scheduler ---
    PROJECTION_POWER   = 300.0
    PROJECTION_SECONDS = 400.0

    # --- Output ---
    SCRIPT_NAME       = "03_synthetic_thermal_sweep"
    EXPORT_PER_JOB_CSV = False    # 38 × 1000-row files if True
    USE_CELL_CACHE     = True     # resume crashed sweeps

    @classmethod
    def validate(cls):
        if not cls.COOLING_SWEEP_VALUES:
            raise ValueError("COOLING_SWEEP_VALUES must be non-empty")
        if not cls.NODE_SWEEP_VALUES:
            raise ValueError("NODE_SWEEP_VALUES must be non-empty")
        if cls.COOLING_SWEEP_NODES not in cls.NODE_SWEEP_VALUES:
            raise ValueError(
                "COOLING_SWEEP_NODES must be a value in NODE_SWEEP_VALUES"
            )
        for c in cls.COOLING_SWEEP_VALUES + cls.NODE_SWEEP_COOLING:
            if not (0 < c <= 100):
                raise ValueError(f"Invalid cooling {c}%")
        for n in cls.NODE_SWEEP_VALUES:
            if n <= 0:
                raise ValueError(f"Invalid node count {n}")
        if cls.N_JOBS <= 0:
            raise ValueError("N_JOBS must be positive")


# =============================================================================
# 2. TERMINAL LOGGING
# =============================================================================
class DualLogger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


# =============================================================================
# 3. PHYSICS PARAMETERS (cooling-dependent)
# =============================================================================
STATE_IDLE      = 0
STATE_ACTIVE    = 1
STATE_THROTTLED = 2
STATE_SHUTDOWN  = 3

GLOBAL_TRACE_CACHE = {}


def build_physics_params(cooling_pct):
    m = cooling_pct / 100.0
    p = {
        "DT":            0.11,
        "IDLE_POWER":    25.0,
        "THROTTLE_TEMP": 87.0,
        "RECOVERY_TEMP": 83.0,
        "SHUTDOWN_TEMP": 90.0,
        "THROTTLE_CAP":  100.0,
        "C_die_0":  8.9324045, "C_die_1": 8.8706836,
        "C_sink_0": 4713.588,  "C_sink_1": 4831.154,
        "R_paste_0": 0.03658,  "R_paste_1": 0.03357,
        "k01": 0.01670, "k10": 0.00283,
        "q0": -8.92023, "q1": -8.94283,
        "h_base_0":   3.97913 * m,
        "h_base_1":   4.76174 * m,
        "h_active_0": 20.9114 * m,
        "h_active_1": 19.8178 * m,
        "T_thresh_0": 70.2506, "T_thresh_1": 67.5134,
        "beta_0": 1.66880, "beta_1": 1.33509,
        "PROJECTION_POWER":   Config.PROJECTION_POWER,
        "PROJECTION_SECONDS": Config.PROJECTION_SECONDS,
    }
    pt = (
        p["DT"], 1.0/p["C_die_0"], 1.0/p["C_die_1"],
        1.0/p["C_sink_0"], 1.0/p["C_sink_1"],
        1.0/p["R_paste_0"], 1.0/p["R_paste_1"],
        p["k01"], p["k10"],
        p["q0"], p["q1"],
        p["h_base_0"], p["h_base_1"],
        p["h_active_0"], p["h_active_1"],
        p["T_thresh_0"], p["T_thresh_1"],
        p["beta_0"], p["beta_1"],
    )
    return p, pt


# =============================================================================
# 4. JIT PHYSICS
# =============================================================================
@njit(cache=True)
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@njit(cache=True)
def step_physics_numba(T_die, T_sink, P_draw, T_amb, params_tuple):
    (DT, inv_C_d0, inv_C_d1, inv_C_s0, inv_C_s1, inv_R_p0, inv_R_p1,
     k01, k10, q0, q1, h_base_0, h_base_1, h_active_0, h_active_1,
     T_thresh_0, T_thresh_1, beta_0, beta_1) = params_tuple

    n = T_die.shape[0]
    T_die_new  = np.empty_like(T_die)
    T_sink_new = np.empty_like(T_sink)

    for i in range(n):
        t_d0, t_d1 = T_die[i, 0], T_die[i, 1]
        t_s0, t_s1 = T_sink[i, 0], T_sink[i, 1]
        p0, p1 = P_draw[i, 0], P_draw[i, 1]

        h0 = h_base_0 + h_active_0 * sigmoid(beta_0 * (t_d0 - T_thresh_0))
        h1 = h_base_1 + h_active_1 * sigmoid(beta_1 * (t_d1 - T_thresh_1))

        dT0_die  = (p0 - (t_d0 - t_s0) * inv_R_p0) * inv_C_d0
        dT0_sink = ((t_d0 - t_s0) * inv_R_p0 + k01 * p1
                    - h0 * (t_s0 - T_amb) + q0) * inv_C_s0
        dT1_die  = (p1 - (t_d1 - t_s1) * inv_R_p1) * inv_C_d1
        dT1_sink = ((t_d1 - t_s1) * inv_R_p1 + k10 * p0
                    - h1 * (t_s1 - T_amb) + q1) * inv_C_s1

        T_die_new[i, 0]  = t_d0 + DT * dT0_die
        T_die_new[i, 1]  = t_d1 + DT * dT1_die
        T_sink_new[i, 0] = t_s0 + DT * dT0_sink
        T_sink_new[i, 1] = t_s1 + DT * dT1_sink

    return T_die_new, T_sink_new


@njit(cache=True)
def find_best_placement_numba(req_gpus, gpu_status, T_die, T_sink,
                              is_thermal_aware, T_amb, params_tuple,
                              proj_power, proj_steps, idle_power):
    n = gpu_status.shape[0]
    cand_nodes = np.empty(n * 2, dtype=np.int32)
    cand_gpus  = np.empty(n * 2, dtype=np.int32)
    num_cands  = 0

    for i in range(n):
        if req_gpus == 2:
            if gpu_status[i, 0] == 0 and gpu_status[i, 1] == 0:
                cand_nodes[num_cands] = i
                cand_gpus[num_cands]  = 2
                num_cands += 1
        elif req_gpus == 1:
            if gpu_status[i, 0] == 0:
                cand_nodes[num_cands] = i
                cand_gpus[num_cands]  = 0
                num_cands += 1
            if gpu_status[i, 1] == 0:
                cand_nodes[num_cands] = i
                cand_gpus[num_cands]  = 1
                num_cands += 1

    if num_cands == 0:
        return -1, -1
    if not is_thermal_aware:
        return cand_nodes[0], cand_gpus[0]

    T_die_proj  = np.empty((num_cands, 2))
    T_sink_proj = np.empty((num_cands, 2))
    P_draw_proj = np.full((num_cands, 2), idle_power)

    for j in range(num_cands):
        nn = cand_nodes[j]
        g  = cand_gpus[j]
        T_die_proj[j, 0]  = T_die[nn, 0]
        T_die_proj[j, 1]  = T_die[nn, 1]
        T_sink_proj[j, 0] = T_sink[nn, 0]
        T_sink_proj[j, 1] = T_sink[nn, 1]
        if g == 2:
            P_draw_proj[j, 0] = proj_power
            P_draw_proj[j, 1] = proj_power
        elif g == 0:
            P_draw_proj[j, 0] = proj_power
            if gpu_status[nn, 1] != 0 and gpu_status[nn, 1] != 3:
                P_draw_proj[j, 1] = proj_power
        else:
            P_draw_proj[j, 1] = proj_power
            if gpu_status[nn, 0] != 0 and gpu_status[nn, 0] != 3:
                P_draw_proj[j, 0] = proj_power

    avg_temps = np.zeros(num_cands)
    for _ in range(proj_steps):
        T_die_proj, T_sink_proj = step_physics_numba(
            T_die_proj, T_sink_proj, P_draw_proj, T_amb, params_tuple
        )
        for j in range(num_cands):
            g = cand_gpus[j]
            if g == 2:
                avg_temps[j] += max(T_die_proj[j, 0], T_die_proj[j, 1])
            elif g == 0:
                avg_temps[j] += T_die_proj[j, 0]
            else:
                avg_temps[j] += T_die_proj[j, 1]

    for j in range(num_cands):
        avg_temps[j] /= proj_steps

    best = np.argmin(avg_temps)
    return cand_nodes[best], cand_gpus[best]


# =============================================================================
# 5. SYNTHETIC WORKLOAD GENERATOR
# =============================================================================
def generate_synthetic_jobs(n_jobs, power_w, duration_s, interarrival_s,
                            req_gpus, dt, jitter_s, seed):
    rng = np.random.default_rng(seed)
    trace_len = max(1, int(round(duration_s / dt)))
    trace = np.full(trace_len, power_w, dtype=np.float32)

    jobs = []
    t_arrive = 0.0
    for i in range(n_jobs):
        jid = f"synth-{i:05d}"
        GLOBAL_TRACE_CACHE[f"{jid}_t0"] = trace
        GLOBAL_TRACE_CACHE[f"{jid}_t1"] = (
            trace if req_gpus == 2 else np.empty(0, dtype=np.float32)
        )
        jobs.append({
            'id': jid, 'requested_gpus': req_gpus,
            'trace_length_0': trace_len,
            'trace_length_1': trace_len if req_gpus == 2 else 0,
            'timeArrived': t_arrive, 'timeStarted': 0.0,
            'currentIndex': 0,
            'workDeficit_0': 0.0, 'workDeficit_1': 0.0,
            'tick_count_0': 0, 'min_temp_0':  float('inf'),
            'max_temp_0':   -float('inf'), 'mean_0': 0.0, 'M2_0': 0.0,
            'tick_count_1': 0, 'min_temp_1':  float('inf'),
            'max_temp_1':   -float('inf'), 'mean_1': 0.0, 'M2_1': 0.0,
            'throttledSteps_0': 0, 'throttledSteps_1': 0,
        })
        step = interarrival_s
        if jitter_s > 0:
            step += rng.uniform(-jitter_s, jitter_s)
        t_arrive += step
    return jobs


# =============================================================================
# 6. CORE SIMULATION
# =============================================================================
def run_simulation(mode, jobs_list, num_nodes, phys, params_tuple):
    total_jobs = len(jobs_list)
    jobs_queue = deque(jobs_list)

    T_die  = np.full((num_nodes, 2), Config.AMBIENT_TEMP_C, dtype=np.float64)
    T_sink = np.full((num_nodes, 2), Config.AMBIENT_TEMP_C, dtype=np.float64)
    P_draw = np.full((num_nodes, 2), phys["IDLE_POWER"], dtype=np.float64)
    gpu_status = np.full((num_nodes, 2), STATE_IDLE, dtype=np.int8)
    gpu_jobs   = np.full((num_nodes, 2), None, dtype=object)

    node_peak_die  = np.full((num_nodes, 2), Config.AMBIENT_TEMP_C, dtype=np.float64)
    node_peak_sink = np.full((num_nodes, 2), Config.AMBIENT_TEMP_C, dtype=np.float64)

    proj_steps = int(phys['PROJECTION_SECONDS'] / phys['DT'])
    time_elapsed = 0.0
    tick_counter = 0
    jobs_completed = 0
    jobs_failed = 0
    failed_job_ids = set()
    completed_stats = []
    is_ta = (mode == 'THERMAL_AWARE')

    with tqdm(total=total_jobs, desc=f"  [{mode}]", unit="job",
              position=1, leave=False,
              bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]") as pbar:

        while jobs_queue or np.any((gpu_status == STATE_ACTIVE) | (gpu_status == STATE_THROTTLED)):
            # 1. Placement (honours arrival time)
            while jobs_queue:
                job = jobs_queue[0]
                if time_elapsed + 1e-9 < job['timeArrived']:
                    break
                cand_n, cand_g = find_best_placement_numba(
                    job['requested_gpus'], gpu_status, T_die, T_sink,
                    is_ta, Config.AMBIENT_TEMP_C, params_tuple,
                    phys['PROJECTION_POWER'], proj_steps, phys['IDLE_POWER']
                )
                if cand_n == -1:
                    break
                job = jobs_queue.popleft()
                job['timeStarted'] = time_elapsed
                job['assignment_temp'] = (
                    max(T_die[cand_n, 0], T_die[cand_n, 1]) if cand_g == 2
                    else T_die[cand_n, cand_g]
                )
                job['_t0'] = GLOBAL_TRACE_CACHE[f"{job['id']}_t0"]
                job['_t1'] = GLOBAL_TRACE_CACHE[f"{job['id']}_t1"]
                if cand_g == 2:
                    gpu_status[cand_n, 0] = gpu_status[cand_n, 1] = STATE_ACTIVE
                    gpu_jobs[cand_n, 0] = gpu_jobs[cand_n, 1] = job
                else:
                    gpu_status[cand_n, cand_g] = STATE_ACTIVE
                    gpu_jobs[cand_n, cand_g]   = job

            # 2. Work deficit + thermal state machine
            P_draw.fill(phys["IDLE_POWER"])
            for n in range(num_nodes):
                p0, p1 = phys["IDLE_POWER"], phys["IDLE_POWER"]
                job0, job1 = gpu_jobs[n, 0], gpu_jobs[n, 1]

                if job0 is not None and job0 is job1:
                    job = job0
                    for gid, tg in ((0, T_die[n, 0]), (1, T_die[n, 1])):
                        job[f'tick_count_{gid}'] += 1
                        job[f'min_temp_{gid}'] = min(job[f'min_temp_{gid}'], tg)
                        job[f'max_temp_{gid}'] = max(job[f'max_temp_{gid}'], tg)
                        d = tg - job[f'mean_{gid}']
                        job[f'mean_{gid}'] += d / job[f'tick_count_{gid}']
                        job[f'M2_{gid}'] += d * (tg - job[f'mean_{gid}'])

                        if tg >= phys["SHUTDOWN_TEMP"]:
                            gpu_status[n, gid] = STATE_SHUTDOWN
                            if job['id'] not in failed_job_ids:
                                failed_job_ids.add(job['id'])
                                jobs_failed += 1
                                pbar.update(1)
                        elif tg >= phys["THROTTLE_TEMP"] and gpu_status[n, gid] == STATE_ACTIVE:
                            gpu_status[n, gid] = STATE_THROTTLED
                        elif tg <= phys["RECOVERY_TEMP"] and gpu_status[n, gid] == STATE_THROTTLED:
                            gpu_status[n, gid] = STATE_ACTIVE
                        if gpu_status[n, gid] == STATE_THROTTLED:
                            job[f'throttledSteps_{gid}'] += 1

                    if (job['workDeficit_0'] <= 0 and job['workDeficit_1'] <= 0
                            and job['currentIndex'] < job['trace_length_0']):
                        job['workDeficit_0'] = job['_t0'][job['currentIndex']]
                        job['workDeficit_1'] = job['_t1'][job['currentIndex']]

                    if job['workDeficit_0'] > 0:
                        p0 = (min(job['workDeficit_0'], phys["THROTTLE_CAP"])
                              if gpu_status[n, 0] == STATE_THROTTLED
                              else job['workDeficit_0'])
                        job['workDeficit_0'] -= p0
                    if job['workDeficit_1'] > 0:
                        p1 = (min(job['workDeficit_1'], phys["THROTTLE_CAP"])
                              if gpu_status[n, 1] == STATE_THROTTLED
                              else job['workDeficit_1'])
                        job['workDeficit_1'] -= p1
                    if job['workDeficit_0'] <= 0 and job['workDeficit_1'] <= 0:
                        job['currentIndex'] += 1
                else:
                    if job0 is not None:
                        t0 = T_die[n, 0]
                        job0['tick_count_0'] += 1
                        job0['min_temp_0'] = min(job0['min_temp_0'], t0)
                        job0['max_temp_0'] = max(job0['max_temp_0'], t0)
                        d0 = t0 - job0['mean_0']
                        job0['mean_0'] += d0 / job0['tick_count_0']
                        job0['M2_0'] += d0 * (t0 - job0['mean_0'])
                        if t0 >= phys["SHUTDOWN_TEMP"]:
                            gpu_status[n, 0] = STATE_SHUTDOWN
                            if job0['id'] not in failed_job_ids:
                                failed_job_ids.add(job0['id'])
                                jobs_failed += 1
                                pbar.update(1)
                        elif t0 >= phys["THROTTLE_TEMP"] and gpu_status[n, 0] == STATE_ACTIVE:
                            gpu_status[n, 0] = STATE_THROTTLED
                        elif t0 <= phys["RECOVERY_TEMP"] and gpu_status[n, 0] == STATE_THROTTLED:
                            gpu_status[n, 0] = STATE_ACTIVE
                        if gpu_status[n, 0] == STATE_THROTTLED:
                            job0['throttledSteps_0'] += 1
                        if job0['workDeficit_0'] <= 0 and job0['currentIndex'] < job0['trace_length_0']:
                            job0['workDeficit_0'] = job0['_t0'][job0['currentIndex']]
                        if job0['workDeficit_0'] > 0:
                            p0 = (min(job0['workDeficit_0'], phys["THROTTLE_CAP"])
                                  if gpu_status[n, 0] == STATE_THROTTLED
                                  else job0['workDeficit_0'])
                            job0['workDeficit_0'] -= p0
                        if job0['workDeficit_0'] <= 0:
                            job0['currentIndex'] += 1

                    if job1 is not None:
                        t1 = T_die[n, 1]
                        job1['tick_count_1'] += 1
                        job1['min_temp_1'] = min(job1['min_temp_1'], t1)
                        job1['max_temp_1'] = max(job1['max_temp_1'], t1)
                        d1 = t1 - job1['mean_1']
                        job1['mean_1'] += d1 / job1['tick_count_1']
                        job1['M2_1'] += d1 * (t1 - job1['mean_1'])
                        if t1 >= phys["SHUTDOWN_TEMP"]:
                            gpu_status[n, 1] = STATE_SHUTDOWN
                            if job1['id'] not in failed_job_ids:
                                failed_job_ids.add(job1['id'])
                                jobs_failed += 1
                                pbar.update(1)
                        elif t1 >= phys["THROTTLE_TEMP"] and gpu_status[n, 1] == STATE_ACTIVE:
                            gpu_status[n, 1] = STATE_THROTTLED
                        elif t1 <= phys["RECOVERY_TEMP"] and gpu_status[n, 1] == STATE_THROTTLED:
                            gpu_status[n, 1] = STATE_ACTIVE
                        if gpu_status[n, 1] == STATE_THROTTLED:
                            job1['throttledSteps_1'] += 1
                        trace = job1['_t1'] if job1['requested_gpus'] == 2 else job1['_t0']
                        tlen  = (job1['trace_length_1'] if job1['requested_gpus'] == 2
                                 else job1['trace_length_0'])
                        if job1['workDeficit_1'] <= 0 and job1['currentIndex'] < tlen:
                            job1['workDeficit_1'] = trace[job1['currentIndex']]
                        if job1['workDeficit_1'] > 0:
                            p1 = (min(job1['workDeficit_1'], phys["THROTTLE_CAP"])
                                  if gpu_status[n, 1] == STATE_THROTTLED
                                  else job1['workDeficit_1'])
                            job1['workDeficit_1'] -= p1
                        if job1['workDeficit_1'] <= 0:
                            job1['currentIndex'] += 1

                P_draw[n, 0], P_draw[n, 1] = p0, p1

            # 3. Physics step + peak tracking
            T_die, T_sink = step_physics_numba(
                T_die, T_sink, P_draw, Config.AMBIENT_TEMP_C, params_tuple
            )
            node_peak_die  = np.maximum(node_peak_die,  T_die)
            node_peak_sink = np.maximum(node_peak_sink, T_sink)

            # 4. Completions
            for n in range(num_nodes):
                for g_id in (0, 1):
                    job = gpu_jobs[n, g_id]
                    if not job:
                        continue
                    if gpu_status[n, g_id] == STATE_SHUTDOWN:
                        gpu_jobs[n, g_id]   = None
                        gpu_status[n, g_id] = STATE_IDLE
                        continue

                    tlen = (job['trace_length_1']
                            if (job['requested_gpus'] == 2 and g_id == 1)
                            else job['trace_length_0'])
                    if job['currentIndex'] >= tlen:
                        if g_id == 0:
                            min_t = job['min_temp_0'] if job['min_temp_0'] != float('inf') else 0
                            max_t = job['max_temp_0'] if job['max_temp_0'] != -float('inf') else 0
                            mean_t = job['mean_0']
                            std_t = (math.sqrt(job['M2_0'] / job['tick_count_0'])
                                     if job['tick_count_0'] > 0 else 0)
                            thr = job['throttledSteps_0']
                        else:
                            min_t = job['min_temp_1'] if job['min_temp_1'] != float('inf') else 0
                            max_t = job['max_temp_1'] if job['max_temp_1'] != -float('inf') else 0
                            mean_t = job['mean_1']
                            std_t = (math.sqrt(job['M2_1'] / job['tick_count_1'])
                                     if job['tick_count_1'] > 0 else 0)
                            thr = job['throttledSteps_1']

                        completed_stats.append({
                            'job_id': job['id'],
                            'node_number': n, 'gpu_index': g_id,
                            'req_gpus': job['requested_gpus'],
                            'wait_time_sec': job['timeStarted'] - job['timeArrived'],
                            'execution_time_sec': time_elapsed - job['timeStarted'],
                            'min_temp_C': min_t, 'max_temp_C': max_t,
                            'mean_temp_C': mean_t, 'temp_std_dev_C': std_t,
                            'was_throttled': thr > 0,
                            'throttle_time_sec': thr * phys["DT"],
                            'assignment_temp_C': job.get('assignment_temp', 0.0),
                        })

                        fully_done = True
                        if job['requested_gpus'] == 2:
                            other = 1 if g_id == 0 else 0
                            if gpu_jobs[n, other] is not None and gpu_jobs[n, other] is job:
                                fully_done = False
                        gpu_status[n, g_id] = STATE_IDLE
                        gpu_jobs[n, g_id]   = None
                        if fully_done:
                            jobs_completed += 1
                            pbar.update(1)

            if tick_counter % 1000 == 0:
                active_ids = set(id(j) for j in gpu_jobs.flatten() if j is not None)
                pbar.set_postfix(OrderedDict([
                    ("Q", len(jobs_queue)), ("A", len(active_ids)),
                    ("Done", jobs_completed), ("Fail", jobs_failed),
                ]))

            time_elapsed += phys["DT"]
            tick_counter += 1

    # Aggregate per job
    unique_jobs = {}
    for s in completed_stats:
        jid = s['job_id']
        if jid not in unique_jobs:
            unique_jobs[jid] = {
                'node_number': s['node_number'],
                'gpu_index': s['gpu_index'] if s['req_gpus'] == 1 else 'BOTH',
                'wait_time_sec': s['wait_time_sec'],
                'execution_time_sec': s['execution_time_sec'],
                'min_temp_C': s['min_temp_C'], 'max_temp_C': s['max_temp_C'],
                'mean_temp_C': s['mean_temp_C'], 'temp_std_dev_C': s['temp_std_dev_C'],
                'was_throttled': s['was_throttled'],
                'throttle_time_sec': s['throttle_time_sec'],
                'assignment_temp_C': s['assignment_temp_C'],
            }
        else:
            u = unique_jobs[jid]
            u['min_temp_C'] = min(u['min_temp_C'], s['min_temp_C'])
            u['max_temp_C'] = max(u['max_temp_C'], s['max_temp_C'])
            u['mean_temp_C'] = (u['mean_temp_C'] + s['mean_temp_C']) / 2.0
            u['temp_std_dev_C'] = (u['temp_std_dev_C'] + s['temp_std_dev_C']) / 2.0
            u['throttle_time_sec'] += s['throttle_time_sec']
            if s['was_throttled']:
                u['was_throttled'] = True

    n_unique = len(unique_jobs)
    if n_unique > 0:
        avg_wait   = sum(j['wait_time_sec'] for j in unique_jobs.values()) / n_unique
        avg_exec   = sum(j['execution_time_sec'] for j in unique_jobs.values()) / n_unique
        min_temp   = min(j['min_temp_C'] for j in unique_jobs.values())
        max_temp   = max(j['max_temp_C'] for j in unique_jobs.values())
        mean_temp  = sum(j['mean_temp_C'] for j in unique_jobs.values()) / n_unique
        avg_std    = sum(j['temp_std_dev_C'] for j in unique_jobs.values()) / n_unique
        tot_thr    = sum(j['throttle_time_sec'] for j in unique_jobs.values())
        avg_assign = sum(j['assignment_temp_C'] for j in unique_jobs.values()) / n_unique
        n_thr      = sum(1 for j in unique_jobs.values() if j['was_throttled'])
    else:
        avg_wait = avg_exec = min_temp = max_temp = mean_temp = 0.0
        avg_std = tot_thr = avg_assign = 0.0
        n_thr = 0

    agg = {
        "total_submitted_jobs": total_jobs,
        "completed_jobs": n_unique,
        "failed_jobs": jobs_failed,
        "simulated_makespan_sec": time_elapsed,
        "avg_wait_time_sec": avg_wait,
        "avg_execution_time_sec": avg_exec,
        "min_temp_C": min_temp, "max_temp_C": max_temp,
        "mean_temp_C": mean_temp,
        "avg_assignment_temp_C": avg_assign,
        "avg_temp_std_dev_C": avg_std,
        "n_throttled_jobs": n_thr,
        "throttle_time_sec": tot_thr,
        "global_peak_die_C":  float(np.max(node_peak_die)),
        "global_peak_sink_C": float(np.max(node_peak_sink)),
    }
    return {
        'mode': mode, 'unique_jobs': unique_jobs, 'agg': agg,
        'node_peak_die':  node_peak_die.tolist(),
        'node_peak_sink': node_peak_sink.tolist(),
    }


# =============================================================================
# 7. CELL SUMMARIES
# =============================================================================
def summarize_cell(cell_id, nodes, cooling, n_jobs, mode, result):
    a = result['agg']
    die_peaks = [max(row) for row in result['node_peak_die']]
    return {
        'cell_id': cell_id, 'nodes': nodes, 'cooling_pct': cooling,
        'n_jobs': n_jobs, 'mode': mode,
        'makespan_s': a['simulated_makespan_sec'],
        'avg_wait_s': a['avg_wait_time_sec'],
        'avg_exec_s': a['avg_execution_time_sec'],
        'peak_die_C':  a['global_peak_die_C'],
        'peak_sink_C': a['global_peak_sink_C'],
        'max_job_temp_C': a['max_temp_C'],
        'mean_job_temp_C': a['mean_temp_C'],
        'avg_assign_temp_C': a['avg_assignment_temp_C'],
        'throttle_count': a['n_throttled_jobs'],
        'throttle_time_s': a['throttle_time_sec'],
        'node_peak_die_max':  max(die_peaks),
        'node_peak_die_min':  min(die_peaks),
        'node_peak_die_mean': float(np.mean(die_peaks)),
        'node_peak_die_std':  float(np.std(die_peaks)),
    }


def build_delta_row(std, ta):
    return {
        'cell_id': std['cell_id'], 'nodes': std['nodes'],
        'cooling_pct': std['cooling_pct'], 'n_jobs': std['n_jobs'],
        'delta_peak_die_C':       ta['peak_die_C'] - std['peak_die_C'],
        'delta_peak_sink_C':      ta['peak_sink_C'] - std['peak_sink_C'],
        'delta_mean_job_temp_C':  ta['mean_job_temp_C'] - std['mean_job_temp_C'],
        'delta_avg_assign_temp_C': ta['avg_assign_temp_C'] - std['avg_assign_temp_C'],
        'delta_avg_exec_s':       ta['avg_exec_s'] - std['avg_exec_s'],
        'delta_throttle_count':   ta['throttle_count'] - std['throttle_count'],
        'delta_throttle_time_s':  ta['throttle_time_s'] - std['throttle_time_s'],
        'delta_makespan_s':       ta['makespan_s'] - std['makespan_s'],
    }


def write_csv(path, headers, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        f.write(','.join(headers) + '\n')
        for r in rows:
            vals = []
            for h in headers:
                v = r.get(h, '')
                vals.append(f"{v:.4f}" if isinstance(v, float) else str(v))
            f.write(','.join(vals) + '\n')


# =============================================================================
# 8. MAIN
# =============================================================================
def main():
    Config.validate()

    script_path = Path(__file__).resolve()
    scripts_dir = script_path.parent.parent
    output_dir  = scripts_dir / "outputs" / "04_simulations" / Config.SCRIPT_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "_cell_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    sys.stdout = DualLogger(output_dir / f"{Config.SCRIPT_NAME}_terminal_output.txt")
    start = time.perf_counter()

    # --- Banner ---
    print("=" * 72)
    print(f"--- STARTING: {Config.SCRIPT_NAME.upper()} ---")
    print("=" * 72)
    print(f"\n[*] SWEEP A -- Cooling sweep at fixed {Config.COOLING_SWEEP_NODES} nodes")
    print(f"      cooling (descending): {Config.COOLING_SWEEP_VALUES}")
    print(f"\n[*] SWEEP B -- Node sweep")
    print(f"      nodes (ascending):   {Config.NODE_SWEEP_VALUES}")
    print(f"      cooling (both):      {Config.NODE_SWEEP_COOLING}")
    print(f"\n[*] WORKLOAD (identical in every cell)")
    print(f"      jobs per cell     : {Config.N_JOBS}")
    print(f"      power per GPU     : {Config.POWER_W} W  (= {2*Config.POWER_W} W per node)")
    print(f"      nominal duration  : {Config.JOB_DURATION_S} s")
    print(f"      interarrival      : {Config.INTERARRIVAL_S} s  "
          f"(gap = {Config.INTERARRIVAL_S - Config.JOB_DURATION_S} s)")
    print(f"      ambient           : {Config.AMBIENT_TEMP_C} C")
    print(f"      projection        : {Config.PROJECTION_POWER} W / {Config.PROJECTION_SECONDS} s")

    # --- Enumerate cells in display order (deduped) ---
    sweep_a = [(Config.COOLING_SWEEP_NODES, c) for c in Config.COOLING_SWEEP_VALUES]
    sweep_b = []
    for c in Config.NODE_SWEEP_COOLING:
        for n in Config.NODE_SWEEP_VALUES:
            sweep_b.append((n, c))

    seen, cells = set(), []
    for cell in sweep_a + sweep_b:
        if cell not in seen:
            seen.add(cell)
            cells.append(cell)

    print(f"\n[*] UNIQUE CELLS TO COMPUTE: {len(cells)}")
    for (n, c) in cells:
        print(f"      {n:>3d} nodes x {c:>3d}% cooling   ({Config.N_JOBS} jobs)")

    # --- JIT warmup ---
    print("\n[*] Warming up JIT engine...")
    _, warm = build_physics_params(100)
    _ = step_physics_numba(np.zeros((1, 2)), np.zeros((1, 2)),
                           np.zeros((1, 2)), 25.0, warm)
    _ = find_best_placement_numba(
        1, np.full((1, 2), STATE_IDLE, dtype=np.int8),
        np.zeros((1, 2)), np.zeros((1, 2)),
        True, 25.0, warm, 250.0, 10, 25.0
    )

    # --- Run sweep ---
    cell_records = {}
    sweep_start = time.perf_counter()

    with tqdm(total=len(cells), desc="Sweep", unit="cell", position=0) as outer:
        for (nodes, cooling) in cells:
            cell_id = f"{nodes}n_{cooling}c"
            outer.set_description(f"Sweep  [{cell_id}]")

            cache_path = cache_dir / f"{cell_id}.pkl"
            cached = None
            if Config.USE_CELL_CACHE and cache_path.exists():
                try:
                    with open(cache_path, 'rb') as f:
                        cached = pickle.load(f)
                    print(f"\n[*] [{cell_id}] Loaded from cache")
                except Exception as e:
                    print(f"\n[!] Cache load failed for {cell_id}: {e} -- rerunning")

            if cached is None:
                phys, pt = build_physics_params(cooling)
                print(f"\n[*] [{cell_id}] h_base_0={phys['h_base_0']:.4f} "
                      f"h_active_0={phys['h_active_0']:.4f}  "
                      f"jobs={Config.N_JOBS}")

                master = generate_synthetic_jobs(
                    n_jobs=Config.N_JOBS,
                    power_w=Config.POWER_W,
                    duration_s=Config.JOB_DURATION_S,
                    interarrival_s=Config.INTERARRIVAL_S,
                    req_gpus=Config.REQ_GPUS,
                    dt=phys['DT'],
                    jitter_s=Config.JITTER_S,
                    seed=Config.RNG_SEED,
                )

                import copy
                fcfs = run_simulation('STANDARD', copy.deepcopy(master),
                                      nodes, phys, pt)
                ta   = run_simulation('THERMAL_AWARE', copy.deepcopy(master),
                                      nodes, phys, pt)

                sum_fcfs = summarize_cell(cell_id, nodes, cooling,
                                          Config.N_JOBS, 'STANDARD', fcfs)
                sum_ta   = summarize_cell(cell_id, nodes, cooling,
                                          Config.N_JOBS, 'THERMAL_AWARE', ta)

                cached = {
                    'nodes': nodes, 'cooling_pct': cooling,
                    'n_jobs': Config.N_JOBS,
                    'STANDARD':      {'agg': fcfs['agg'],
                                      'node_peak_die':  fcfs['node_peak_die'],
                                      'node_peak_sink': fcfs['node_peak_sink'],
                                      'summary': sum_fcfs},
                    'THERMAL_AWARE': {'agg': ta['agg'],
                                      'node_peak_die':  ta['node_peak_die'],
                                      'node_peak_sink': ta['node_peak_sink'],
                                      'summary': sum_ta},
                }
                if Config.USE_CELL_CACHE:
                    with open(cache_path, 'wb') as f:
                        pickle.dump(cached, f)

            cell_records[(nodes, cooling)] = cached
            outer.update(1)

    elapsed_sweep = time.perf_counter() - sweep_start

    # --- Build all output tables ---
    print("\n[*] Writing output tables...")

    wide_headers = [
        'cooling_pct', 'nodes', 'n_jobs',
        'FCFS_peak_die_C', 'TA_peak_die_C', 'delta_peak_die_C',
        'FCFS_mean_job_temp_C', 'TA_mean_job_temp_C', 'delta_mean_job_temp_C',
        'FCFS_throttle_count', 'TA_throttle_count', 'delta_throttle_count',
        'FCFS_throttle_time_s', 'TA_throttle_time_s', 'delta_throttle_time_s',
        'FCFS_avg_exec_s', 'TA_avg_exec_s', 'delta_avg_exec_s',
        'FCFS_makespan_s', 'TA_makespan_s',
    ]

    def wide_row(nodes, cooling):
        rec = cell_records[(nodes, cooling)]
        std, ta = rec['STANDARD']['summary'], rec['THERMAL_AWARE']['summary']
        return {
            'cooling_pct': cooling, 'nodes': nodes, 'n_jobs': rec['n_jobs'],
            'FCFS_peak_die_C': std['peak_die_C'],
            'TA_peak_die_C':   ta['peak_die_C'],
            'delta_peak_die_C': ta['peak_die_C'] - std['peak_die_C'],
            'FCFS_mean_job_temp_C': std['mean_job_temp_C'],
            'TA_mean_job_temp_C':   ta['mean_job_temp_C'],
            'delta_mean_job_temp_C': ta['mean_job_temp_C'] - std['mean_job_temp_C'],
            'FCFS_throttle_count': std['throttle_count'],
            'TA_throttle_count':   ta['throttle_count'],
            'delta_throttle_count': ta['throttle_count'] - std['throttle_count'],
            'FCFS_throttle_time_s': std['throttle_time_s'],
            'TA_throttle_time_s':   ta['throttle_time_s'],
            'delta_throttle_time_s': ta['throttle_time_s'] - std['throttle_time_s'],
            'FCFS_avg_exec_s': std['avg_exec_s'],
            'TA_avg_exec_s':   ta['avg_exec_s'],
            'delta_avg_exec_s': ta['avg_exec_s'] - std['avg_exec_s'],
            'FCFS_makespan_s': std['makespan_s'],
            'TA_makespan_s':   ta['makespan_s'],
        }

    cooling_rows = [wide_row(Config.COOLING_SWEEP_NODES, c)
                    for c in Config.COOLING_SWEEP_VALUES]
    node_20_rows = [wide_row(n, 20) for n in Config.NODE_SWEEP_VALUES]
    node_100_rows = [wide_row(n, 100) for n in Config.NODE_SWEEP_VALUES]

    write_csv(output_dir / "01_cooling_sweep.csv",        wide_headers, cooling_rows)
    write_csv(output_dir / "02_node_sweep_20pct.csv",     wide_headers, node_20_rows)
    write_csv(output_dir / "03_node_sweep_100pct.csv",    wide_headers, node_100_rows)

    # Flat per-mode table
    flat_headers = ['cell_id', 'nodes', 'cooling_pct', 'n_jobs', 'mode',
                    'makespan_s', 'avg_wait_s', 'avg_exec_s',
                    'peak_die_C', 'peak_sink_C',
                    'max_job_temp_C', 'mean_job_temp_C', 'avg_assign_temp_C',
                    'throttle_count', 'throttle_time_s',
                    'node_peak_die_max', 'node_peak_die_min',
                    'node_peak_die_mean', 'node_peak_die_std']
    flat_rows = []
    for (n, c) in cells:
        for mode in ('STANDARD', 'THERMAL_AWARE'):
            flat_rows.append(cell_records[(n, c)][mode]['summary'])
    write_csv(output_dir / "04_all_cells.csv", flat_headers, flat_rows)

    # Deltas
    delta_headers = ['cell_id', 'nodes', 'cooling_pct', 'n_jobs',
                     'delta_peak_die_C', 'delta_peak_sink_C',
                     'delta_mean_job_temp_C', 'delta_avg_assign_temp_C',
                     'delta_avg_exec_s',
                     'delta_throttle_count', 'delta_throttle_time_s',
                     'delta_makespan_s']
    delta_rows = [build_delta_row(cell_records[(n, c)]['STANDARD']['summary'],
                                  cell_records[(n, c)]['THERMAL_AWARE']['summary'])
                  for (n, c) in cells]
    write_csv(output_dir / "05_deltas.csv", delta_headers, delta_rows)

    # Per-node peaks (long format)
    pn_headers = ['cell_id', 'nodes', 'cooling_pct', 'mode',
                  'node_id', 'peak_die_C', 'peak_sink_C']
    pn_rows = []
    for (n, c) in cells:
        cid = f"{n}n_{c}c"
        for mode in ('STANDARD', 'THERMAL_AWARE'):
            peaks_die  = cell_records[(n, c)][mode]['node_peak_die']
            peaks_sink = cell_records[(n, c)][mode]['node_peak_sink']
            for nid in range(n):
                pn_rows.append({
                    'cell_id': cid, 'nodes': n, 'cooling_pct': c,
                    'mode': mode, 'node_id': nid,
                    'peak_die_C':  max(peaks_die[nid]),
                    'peak_sink_C': peaks_sink[nid][0],
                })
    write_csv(output_dir / "06_per_node_peaks.csv", pn_headers, pn_rows)

    # Metadata
    metadata = {
        'System_Configuration': {
            'script': Config.SCRIPT_NAME,
            'cooling_sweep_values':  Config.COOLING_SWEEP_VALUES,
            'cooling_sweep_nodes':   Config.COOLING_SWEEP_NODES,
            'node_sweep_values':     Config.NODE_SWEEP_VALUES,
            'node_sweep_cooling':    Config.NODE_SWEEP_COOLING,
            'n_jobs': Config.N_JOBS,
            'power_W_per_gpu': Config.POWER_W,
            'job_duration_s': Config.JOB_DURATION_S,
            'interarrival_s': Config.INTERARRIVAL_S,
            'jitter_s': Config.JITTER_S,
            'req_gpus': Config.REQ_GPUS,
            'ambient_temp_C': Config.AMBIENT_TEMP_C,
            'projection_power_W': Config.PROJECTION_POWER,
            'projection_seconds': Config.PROJECTION_SECONDS,
        },
        'Cells': {
            f"{n}n_{c}c": {
                'nodes': n, 'cooling_pct': c,
                'n_jobs': cell_records[(n, c)]['n_jobs'],
                'STANDARD':      cell_records[(n, c)]['STANDARD']['agg'],
                'THERMAL_AWARE': cell_records[(n, c)]['THERMAL_AWARE']['agg'],
            }
            for (n, c) in cells
        },
        'Sweep_runtime_sec': elapsed_sweep,
    }
    with open(output_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

    # --- Terminal summary tables ---
    def print_table(title, rows):
        print("\n" + "=" * 100)
        print(title)
        print("=" * 100)
        print(f"{'Cool%':>6} | {'Nodes':>6} | "
              f"{'FCFS pk':>8} {'TA pk':>8} {'Δ pk':>8} | "
              f"{'FCFS thr':>9} {'TA thr':>8} | "
              f"{'FCFS exec':>10} {'TA exec':>9}")
        print("-" * 100)
        for r in rows:
            print(f"{r['cooling_pct']:>5}% | {r['nodes']:>6} | "
                  f"{r['FCFS_peak_die_C']:>8.2f} {r['TA_peak_die_C']:>8.2f} "
                  f"{r['delta_peak_die_C']:>+8.2f} | "
                  f"{int(r['FCFS_throttle_count']):>9} "
                  f"{int(r['TA_throttle_count']):>8} | "
                  f"{r['FCFS_avg_exec_s']:>10.2f} {r['TA_avg_exec_s']:>9.2f}")

    print_table(f"SWEEP A -- Cooling sweep ({Config.COOLING_SWEEP_NODES} nodes)", cooling_rows)
    print_table("SWEEP B -- Node sweep @ 20% cooling", node_20_rows)
    print_table("SWEEP B -- Node sweep @ 100% cooling", node_100_rows)

    elapsed = time.perf_counter() - start
    print(f"\n[*] Sweep wall time: {str(timedelta(seconds=int(elapsed)))}")
    print(f"[*] Outputs saved to: {output_dir}")
    print(f"[*] Log saved to    : {output_dir / (Config.SCRIPT_NAME + '_terminal_output.txt')}")

    sys.stdout = sys.stdout.terminal


if __name__ == "__main__":
    main()