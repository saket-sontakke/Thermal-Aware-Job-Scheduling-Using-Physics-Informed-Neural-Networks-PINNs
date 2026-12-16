"""
===============================================================================
Script Name: 04_synthetic_thermal_simulator_sweep.py
Description: Final FCFS vs THERMAL_AWARE sweep for the digital-twin paper.

             Sweep: 8 node counts (2..256) x 2 coolings (20 %, 100 %)
                    x 2 schedulers (STANDARD, THERMAL_AWARE)
                    = 16 cells x 2 runs = 32 total simulations.

             Workload (identical in every cell):
               - 1000 jobs per cell
               - 300 W per GPU (600 W per node, 2 GPUs per node)
               - 300 s nominal execution
               - 330 s interarrival (30 s gap)
               - V100 SXM2 TDP stress test
               - ambient 30 C

             Outputs:
               01_node_sweep_20pct.csv    -- 8 rows, FCFS vs TA + dispatch evidence
               02_node_sweep_100pct.csv   -- same
               03_all_cells.csv           -- 32 rows flat, per mode
               04_deltas.csv              -- 16 rows, TA-minus-FCFS only
               05_per_node_peaks.csv      -- long format per (cell, mode, node)
               06_dispatch_log.csv        -- per-dispatch evidence (32k rows)
               metadata.json              -- full config + aggregates

===============================================================================
SCOPE NOTE -- ROUND_ROBIN EXCLUDED
===============================================================================
Round-robin was trialled as a third scheduler in a separate validation run
(6 cells x 250 jobs, results archived, not included in this script). Key
finding:

    RR and THERMAL_AWARE produce IDENTICAL schedules in this workload
    because all jobs are identical (constant 300 W, 300 s), all nodes
    start at ambient, and the queue is empty at every dispatch. In that
    regime, thermal state is a pure function of time-since-last-use, and
    RR's "advance from last-selected" rule reduces to TA's "coolest
    candidate" rule. Both selected the coolest candidate in 100 % of
    dispatches across all cells.

    RR and TA would diverge only under preconditioned heterogeneous
    temperatures, heterogeneous job power, or queueing -- conditions
    outside the scope of the digital-twin demonstration in this paper.

Paper claim therefore is:
    "The simulator distinguishes FCFS from thermal-aware placement and
     quantifies the thermal consequences."

Paper claim is NOT:
    "Thermal-aware placement outperforms all oblivious baselines."

Suggested limitation-section paragraph:
    "In the current sequential workload, round-robin placement (advance
     from last-selected node) is mathematically equivalent to thermal-
     aware placement because thermal state is a pure function of recency.
     The two policies would diverge only under preconditioned hetero-
     geneous temperatures, heterogeneous job power, or queueing --
     conditions outside the scope of this digital-twin demonstration."

===============================================================================
FIXES APPLIED (all verified against the 250-job validation run)
===============================================================================
1. INTEGER SIMULATION TICKS -- time_elapsed derived from tick_counter * DT;
   verified avg_exec_s = 299.9700 (2727 x 0.11) exactly, avg_wait_s = 0.0000.
2. CANDIDATE-TEMPERATURE LOGGING -- per-dispatch evidence (rank of selected,
   % coolest, % hottest, candidate spread) captured in 06_dispatch_log.csv
   and aggregated into 01/02/03.
3. PER-NODE SINK REPORTING -- max(peaks_sink[nid]) instead of [nid][0].
4. SHUTDOWN ACCOUNTING (2-GPU jobs) -- both GPUs terminate on shutdown;
   failed-job guard prevents double-counting.
5. METADATA RENAME -- agg['throttle_time_sec'] -> agg['throttle_gpu_s'].
6. CACHE DISABLED -- USE_CELL_CACHE = False.

===============================================================================
KNOWN NON-FIXES (also in metadata.json under known_non_fixes)
===============================================================================
- avg_temp_std_dev_C: averages per-job std devs (NOT pooled). Only appears
  in 03_all_cells.csv; not in paper tables 01/02/04.
- No post-workload cooling tail. Peak die temperature always occurs during
  load, never during decay. Rename metric "peak die during workload" in paper.
- Projection horizon 400 s vs job 300 s: conservative choice. One sentence
  in methods.
- 300 W constant power is a V100 SXM2 TDP stress test, not representative
  of average production load. Framed honestly in methods.
- No preconditioned hot/cold experiment. Endogenous heterogeneity suffices.
===============================================================================
"""

import sys
import time
import json
import math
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
    """
    For a quick smoke test before launching the full sweep, temporarily set:
        SWEEP_NODES = [2, 8, 32]
        N_JOBS      = 250
    Then revert to the values below for the production run.
    """

    # --- Sweep axes ---
    SWEEP_NODES       = [2, 4, 8, 16, 32, 64, 128, 256]
    SWEEP_COOLING_PCT = [20, 100]

    # --- Schedulers (FCFS vs thermal-aware only) ---
    SCHEDULERS = ['STANDARD', 'THERMAL_AWARE']

    # --- Workload (identical in every cell) ---
    N_JOBS         = 1000
    POWER_W        = 300.0        # per GPU; 2 GPUs/node => 600 W/node
    JOB_DURATION_S = 300.0        # nominal
    INTERARRIVAL_S = 330.0        # 300 s work + 30 s gap
    JITTER_S       = 0.0
    REQ_GPUS       = 2            # full node
    RNG_SEED       = 42

    # --- Environment ---
    AMBIENT_TEMP_C = 30

    # --- Scheduler projection ---
    PROJECTION_POWER   = 300.0
    PROJECTION_SECONDS = 400.0

    # --- Output ---
    SCRIPT_NAME                = "04_synthetic_thermal_simulator_sweep"
    EXPORT_PER_DISPATCH_CSV    = True
    EXPORT_PER_CELL_NODE_PEAKS = True
    USE_CELL_CACHE             = False    # must clear _cell_cache/ if True

    @classmethod
    def validate(cls):
        if not cls.SWEEP_NODES:
            raise ValueError("SWEEP_NODES empty")
        if not cls.SWEEP_COOLING_PCT:
            raise ValueError("SWEEP_COOLING_PCT empty")
        valid = {'STANDARD', 'THERMAL_AWARE'}
        for s in cls.SCHEDULERS:
            if s not in valid:
                raise ValueError(f"Unknown scheduler '{s}' (RR removed)")
        for c in cls.SWEEP_COOLING_PCT:
            if not (0 < c <= 100):
                raise ValueError(f"Invalid cooling {c}%")
        for n in cls.SWEEP_NODES:
            if n <= 0:
                raise ValueError(f"Invalid nodes {n}")
        if cls.N_JOBS <= 0:
            raise ValueError("N_JOBS must be positive")
        if not (20 <= cls.AMBIENT_TEMP_C <= 45):
            raise ValueError("AMBIENT_TEMP_C must be in [20, 45]")


# =============================================================================
# 2. TERMINAL LOGGING
# =============================================================================
class DualLogger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, "w", encoding="utf-8")
    def write(self, m):
        self.terminal.write(m)
        self.log.write(m)
    def flush(self):
        self.terminal.flush()
        self.log.flush()


# =============================================================================
# 3. PHYSICS + STATE CONSTANTS
# =============================================================================
STATE_IDLE      = 0
STATE_ACTIVE    = 1
STATE_THROTTLED = 2
STATE_SHUTDOWN  = 3

GLOBAL_TRACE_CACHE = {}


def build_physics_params(cooling_pct):
    m = cooling_pct / 100.0
    p = {
        "DT": 0.11, "IDLE_POWER": 25.0,
        "THROTTLE_TEMP": 87.0, "RECOVERY_TEMP": 83.0,
        "SHUTDOWN_TEMP": 90.0, "THROTTLE_CAP": 100.0,
        "C_die_0": 8.9324045, "C_die_1": 8.8706836,
        "C_sink_0": 4713.588, "C_sink_1": 4831.154,
        "R_paste_0": 0.03658, "R_paste_1": 0.03357,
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
        p["k01"], p["k10"], p["q0"], p["q1"],
        p["h_base_0"], p["h_base_1"],
        p["h_active_0"], p["h_active_1"],
        p["T_thresh_0"], p["T_thresh_1"],
        p["beta_0"], p["beta_1"],
    )
    return p, pt


# =============================================================================
# 4. JIT PHYSICS + PLACEMENT (returns candidate-temperature evidence)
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
    """
    Returns:
        best_n         (int32) selected node, or -1 if no candidates
        best_g         (int32) selected GPU index (0, 1, or 2 for both)
        num_cands      (int32)
        cand_nodes_arr (int32[])
        cand_temps_arr (float64[])  max die temp per candidate
        rank           (int32) rank of selected by temp, 1 = coolest, -1 = none
    """
    n = gpu_status.shape[0]
    cand_nodes = np.empty(n * 2, dtype=np.int32)
    cand_gpus  = np.empty(n * 2, dtype=np.int32)
    cand_temps = np.zeros(n * 2, dtype=np.float64)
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
        return -1, -1, 0, cand_nodes, cand_temps, -1

    # Record current max die temp of each candidate
    for j in range(num_cands):
        nn = cand_nodes[j]
        cand_temps[j] = max(T_die[nn, 0], T_die[nn, 1])

    # --- Selection ---
    if not is_thermal_aware:
        best_idx = 0  # FCFS: lowest index

    else:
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
        best_idx = np.argmin(avg_temps)

    # Rank of selected by current candidate temperature (1 = coolest)
    rank = 1
    for j in range(num_cands):
        if cand_temps[j] < cand_temps[best_idx]:
            rank += 1

    return cand_nodes[best_idx], cand_gpus[best_idx], num_cands, \
           cand_nodes, cand_temps, rank


# =============================================================================
# 5. SYNTHETIC WORKLOAD
# =============================================================================
def generate_synthetic_jobs(n_jobs, power_w, duration_s, interarrival_s,
                            req_gpus, dt, jitter_s, seed):
    rng = np.random.default_rng(seed)
    trace_len = max(1, int(round(duration_s / dt)))
    trace = np.full(trace_len, power_w, dtype=np.float32)

    jobs = []
    t_arrive_s = 0.0
    for i in range(n_jobs):
        jid = f"synth-{i:05d}"
        GLOBAL_TRACE_CACHE[f"{jid}_t0"] = trace
        GLOBAL_TRACE_CACHE[f"{jid}_t1"] = (
            trace if req_gpus == 2 else np.empty(0, dtype=np.float32)
        )
        arrival_tick = int(round(t_arrive_s / dt))
        jobs.append({
            'id': jid, 'requested_gpus': req_gpus,
            'trace_length_0': trace_len,
            'trace_length_1': trace_len if req_gpus == 2 else 0,
            'timeArrived': t_arrive_s,
            'arrival_tick': arrival_tick,
            'start_tick': -1,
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
        t_arrive_s += step
    return jobs


# =============================================================================
# 6. CORE SIMULATION
# =============================================================================
def run_simulation(mode, jobs_list, num_nodes, phys, params_tuple):
    total_jobs = len(jobs_list)
    jobs_queue = deque(jobs_list)
    DT = phys["DT"]
    is_thermal_aware = (mode == 'THERMAL_AWARE')

    T_die  = np.full((num_nodes, 2), Config.AMBIENT_TEMP_C, dtype=np.float64)
    T_sink = np.full((num_nodes, 2), Config.AMBIENT_TEMP_C, dtype=np.float64)
    P_draw = np.full((num_nodes, 2), phys["IDLE_POWER"], dtype=np.float64)
    gpu_status = np.full((num_nodes, 2), STATE_IDLE, dtype=np.int8)
    gpu_jobs   = np.full((num_nodes, 2), None, dtype=object)

    node_peak_die  = np.full((num_nodes, 2), Config.AMBIENT_TEMP_C, dtype=np.float64)
    node_peak_sink = np.full((num_nodes, 2), Config.AMBIENT_TEMP_C, dtype=np.float64)

    proj_steps = int(phys['PROJECTION_SECONDS'] / DT)
    tick_counter = 0
    jobs_completed = 0
    jobs_failed = 0
    failed_job_ids = set()
    completed_stats = []
    dispatch_log = []

    with tqdm(total=total_jobs, desc=f"  [{mode}]", unit="job",
              position=1, leave=False,
              bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]") as pbar:

        while jobs_queue or np.any((gpu_status == STATE_ACTIVE) | (gpu_status == STATE_THROTTLED)):

            # --- 1. Placement (integer-tick arrival gate) ---
            while jobs_queue:
                job = jobs_queue[0]
                if tick_counter < job['arrival_tick']:
                    break
                (cand_n, cand_g, n_cand,
                 cand_nodes_arr, cand_temps_arr, rank) = find_best_placement_numba(
                    job['requested_gpus'], gpu_status, T_die, T_sink,
                    is_thermal_aware,
                    Config.AMBIENT_TEMP_C, params_tuple,
                    phys['PROJECTION_POWER'], proj_steps, phys['IDLE_POWER']
                )
                if cand_n == -1:
                    break

                # Capture candidate evidence before mutating state
                if n_cand > 0:
                    cand_temps_list = cand_temps_arr[:n_cand].tolist()
                    dispatch_log.append({
                        'job_id':        job['id'],
                        'dispatch_tick': int(tick_counter),
                        'dispatch_s':    float(tick_counter * DT),
                        'n_candidates':  int(n_cand),
                        'cand_T_max':    float(max(cand_temps_list)),
                        'cand_T_min':    float(min(cand_temps_list)),
                        'cand_spread':   float(max(cand_temps_list) - min(cand_temps_list)),
                        'selected_node': int(cand_n),
                        'selected_T':    float(max(T_die[cand_n, 0], T_die[cand_n, 1])),
                        'rank_of_selected': int(rank),
                        'was_coolest':   bool(rank == 1),
                    })

                job = jobs_queue.popleft()
                job['start_tick'] = int(tick_counter)
                job['timeStarted'] = float(tick_counter * DT)
                job['assignment_temp'] = (
                    max(T_die[cand_n, 0], T_die[cand_n, 1]) if cand_g == 2
                    else T_die[cand_n, cand_g]
                )
                job['_t0'] = GLOBAL_TRACE_CACHE[f"{job['id']}_t0"]
                job['_t1'] = GLOBAL_TRACE_CACHE[f"{job['id']}_t1"]

                if cand_g == 2:
                    gpu_status[cand_n, 0] = gpu_status[cand_n, 1] = STATE_ACTIVE
                    gpu_jobs[cand_n, 0]   = gpu_jobs[cand_n, 1]   = job
                else:
                    gpu_status[cand_n, cand_g] = STATE_ACTIVE
                    gpu_jobs[cand_n, cand_g]   = job

            # --- 2. Work deficit + thermal state machine ---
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
                            # Shut down BOTH GPUs of a 2-GPU job
                            gpu_status[n, gid] = STATE_SHUTDOWN
                            other_gid = 1 if gid == 0 else 0
                            gpu_status[n, other_gid] = STATE_SHUTDOWN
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

            # --- 3. Physics + peak tracking ---
            T_die, T_sink = step_physics_numba(
                T_die, T_sink, P_draw, Config.AMBIENT_TEMP_C, params_tuple
            )
            node_peak_die  = np.maximum(node_peak_die,  T_die)
            node_peak_sink = np.maximum(node_peak_sink, T_sink)

            # --- 4. Completions (integer-tick) ---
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
                        if job['id'] in failed_job_ids:
                            gpu_status[n, g_id] = STATE_IDLE
                            gpu_jobs[n, g_id]   = None
                            continue

                        if g_id == 0:
                            min_t = job['min_temp_0'] if job['min_temp_0'] != float('inf') else 0
                            max_t = job['max_temp_0'] if job['max_temp_0'] != -float('inf') else 0
                            mean_t = job['mean_0']
                            std_t  = (math.sqrt(job['M2_0'] / job['tick_count_0'])
                                      if job['tick_count_0'] > 0 else 0)
                            thr = job['throttledSteps_0']
                        else:
                            min_t = job['min_temp_1'] if job['min_temp_1'] != float('inf') else 0
                            max_t = job['max_temp_1'] if job['max_temp_1'] != -float('inf') else 0
                            mean_t = job['mean_1']
                            std_t  = (math.sqrt(job['M2_1'] / job['tick_count_1'])
                                      if job['tick_count_1'] > 0 else 0)
                            thr = job['throttledSteps_1']

                        exec_ticks = int(tick_counter - job['start_tick'] + 1)
                        wait_ticks = int(job['start_tick'] - job['arrival_tick'])
                        exec_s = exec_ticks * DT
                        wait_s = wait_ticks * DT

                        completed_stats.append({
                            'job_id': job['id'],
                            'node_number': n, 'gpu_index': g_id,
                            'req_gpus': job['requested_gpus'],
                            'wait_time_sec': wait_s,
                            'execution_time_sec': exec_s,
                            'min_temp_C': min_t, 'max_temp_C': max_t,
                            'mean_temp_C': mean_t, 'temp_std_dev_C': std_t,
                            'was_throttled': thr > 0,
                            'throttle_gpu_s': thr * DT,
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

            tick_counter += 1

    # --- Aggregate per job ---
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
                'throttle_gpu_s': s['throttle_gpu_s'],
                'assignment_temp_C': s['assignment_temp_C'],
            }
        else:
            u = unique_jobs[jid]
            u['min_temp_C'] = min(u['min_temp_C'], s['min_temp_C'])
            u['max_temp_C'] = max(u['max_temp_C'], s['max_temp_C'])
            u['mean_temp_C'] = (u['mean_temp_C'] + s['mean_temp_C']) / 2.0
            u['temp_std_dev_C'] = (u['temp_std_dev_C'] + s['temp_std_dev_C']) / 2.0
            u['throttle_gpu_s'] += s['throttle_gpu_s']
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
        tot_thr    = sum(j['throttle_gpu_s'] for j in unique_jobs.values())
        avg_assign = sum(j['assignment_temp_C'] for j in unique_jobs.values()) / n_unique
        n_thr      = sum(1 for j in unique_jobs.values() if j['was_throttled'])
    else:
        avg_wait = avg_exec = min_temp = max_temp = mean_temp = 0.0
        avg_std = tot_thr = avg_assign = 0.0
        n_thr = 0

    makespan_s = tick_counter * DT

    # --- Dispatch-evidence aggregates ---
    if dispatch_log:
        spreads = [d['cand_spread'] for d in dispatch_log]
        ranks   = [d['rank_of_selected'] for d in dispatch_log]
        n_disp  = len(dispatch_log)
        disp_agg = {
            'dispatch_n': n_disp,
            'dispatch_avg_spread_C': float(np.mean(spreads)),
            'dispatch_pct_spread_gt5C': 100.0 * sum(1 for s in spreads if s > 5.0) / n_disp,
            'dispatch_avg_rank_of_selected': float(np.mean(ranks)),
            'dispatch_pct_selected_coolest': 100.0 * sum(1 for r in ranks if r == 1) / n_disp,
            'dispatch_pct_selected_hottest': 100.0 * sum(
                1 for d in dispatch_log if d['rank_of_selected'] == d['n_candidates']
            ) / n_disp,
        }
    else:
        disp_agg = {
            'dispatch_n': 0, 'dispatch_avg_spread_C': 0.0,
            'dispatch_pct_spread_gt5C': 0.0,
            'dispatch_avg_rank_of_selected': 0.0,
            'dispatch_pct_selected_coolest': 0.0,
            'dispatch_pct_selected_hottest': 0.0,
        }

    agg = {
        "total_submitted_jobs": total_jobs,
        "completed_jobs": n_unique,
        "failed_jobs": jobs_failed,
        "simulated_makespan_sec": makespan_s,
        "avg_wait_time_sec": avg_wait,
        "avg_execution_time_sec": avg_exec,
        "min_temp_C": min_temp, "max_temp_C": max_temp,
        "mean_temp_C": mean_temp,
        "avg_assignment_temp_C": avg_assign,
        "avg_temp_std_dev_C": avg_std,
        "n_throttled_jobs": n_thr,
        "throttle_gpu_s": tot_thr,
        "global_peak_die_C":  float(np.max(node_peak_die)),
        "global_peak_sink_C": float(np.max(node_peak_sink)),
        **disp_agg,
    }

    return {
        'mode': mode, 'unique_jobs': unique_jobs, 'agg': agg,
        'node_peak_die':  node_peak_die.tolist(),
        'node_peak_sink': node_peak_sink.tolist(),
        'dispatch_log': dispatch_log,
    }


# =============================================================================
# 7. CSV HELPERS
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
        'jobs_throttled': a['n_throttled_jobs'],
        'throttle_gpu_s': a['throttle_gpu_s'],
        'node_peak_die_max':  max(die_peaks),
        'node_peak_die_min':  min(die_peaks),
        'node_peak_die_mean': float(np.mean(die_peaks)),
        'node_peak_die_std':  float(np.std(die_peaks)),
        'dispatch_n': a['dispatch_n'],
        'dispatch_avg_spread_C': a['dispatch_avg_spread_C'],
        'dispatch_pct_spread_gt5C': a['dispatch_pct_spread_gt5C'],
        'dispatch_avg_rank_of_selected': a['dispatch_avg_rank_of_selected'],
        'dispatch_pct_selected_coolest': a['dispatch_pct_selected_coolest'],
        'dispatch_pct_selected_hottest': a['dispatch_pct_selected_hottest'],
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

    print("=" * 78)
    print(f"--- STARTING: {Config.SCRIPT_NAME.upper()} ---")
    print("=" * 78)
    print(f"\n[*] SWEEP (FCFS vs THERMAL_AWARE)")
    print(f"      nodes      : {Config.SWEEP_NODES}")
    print(f"      cooling    : {Config.SWEEP_COOLING_PCT} %")
    print(f"      schedulers : {Config.SCHEDULERS}")
    print(f"\n[*] WORKLOAD")
    print(f"      jobs/cell  : {Config.N_JOBS}")
    print(f"      power      : {Config.POWER_W} W/GPU "
          f"(= {2*Config.POWER_W} W/node)")
    print(f"      duration   : {Config.JOB_DURATION_S} s nominal")
    print(f"      interarrival: {Config.INTERARRIVAL_S} s "
          f"(gap = {Config.INTERARRIVAL_S - Config.JOB_DURATION_S} s)")
    print(f"      ambient    : {Config.AMBIENT_TEMP_C} C")
    print(f"      projection : {Config.PROJECTION_POWER} W / "
          f"{Config.PROJECTION_SECONDS} s")
    print(f"\n[*] CACHE: {'ENABLED' if Config.USE_CELL_CACHE else 'DISABLED'}")

    cells = []
    for c in Config.SWEEP_COOLING_PCT:
        for n in Config.SWEEP_NODES:
            cells.append((n, c))

    print(f"\n[*] CELLS: {len(cells)}  "
          f"({len(cells) * len(Config.SCHEDULERS)} total runs)")

    # --- JIT warmup ---
    print("\n[*] Warming up JIT...")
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
    all_dispatch_rows = []
    sweep_start = time.perf_counter()

    with tqdm(total=len(cells), desc="Sweep", unit="cell", position=0) as outer:
        for (nodes, cooling) in cells:
            cell_id = f"{nodes}n_{cooling}c"
            outer.set_description(f"Sweep  [{cell_id}]")

            cache_path = cache_dir / f"{cell_id}.pkl"
            cached = None
            if Config.USE_CELL_CACHE and cache_path.exists():
                try:
                    import pickle
                    with open(cache_path, 'rb') as f:
                        cached = pickle.load(f)
                    print(f"\n[*] [{cell_id}] Loaded from cache")
                except Exception as e:
                    print(f"\n[!] Cache load failed for {cell_id}: {e}")

            if cached is None:
                phys, pt = build_physics_params(cooling)
                print(f"\n[*] [{cell_id}] h_base_0={phys['h_base_0']:.4f} "
                      f"h_active_0={phys['h_active_0']:.4f}  jobs={Config.N_JOBS}")

                import copy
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

                cached = {'nodes': nodes, 'cooling_pct': cooling,
                          'n_jobs': Config.N_JOBS}

                for mode in Config.SCHEDULERS:
                    res = run_simulation(mode, copy.deepcopy(master),
                                         nodes, phys, pt)
                    summary = summarize_cell(cell_id, nodes, cooling,
                                             Config.N_JOBS, mode, res)
                    cached[mode] = {
                        'agg': res['agg'],
                        'node_peak_die':  res['node_peak_die'],
                        'node_peak_sink': res['node_peak_sink'],
                        'summary': summary,
                    }
                    for d in res['dispatch_log']:
                        all_dispatch_rows.append({
                            'cell_id': cell_id, 'nodes': nodes,
                            'cooling_pct': cooling, 'mode': mode,
                            **d,
                        })

                if Config.USE_CELL_CACHE:
                    import pickle
                    with open(cache_path, 'wb') as f:
                        pickle.dump(cached, f)

            cell_records[(nodes, cooling)] = cached
            outer.update(1)

    elapsed_sweep = time.perf_counter() - sweep_start

    # --- Output tables ---
    print("\n[*] Writing output tables...")

    def wide_row(nodes, cooling):
        rec = cell_records[(nodes, cooling)]
        F = rec['STANDARD']['summary']
        T = rec['THERMAL_AWARE']['summary']
        return {
            'cooling_pct': cooling, 'nodes': nodes, 'n_jobs': rec['n_jobs'],
            'FCFS_peak_die_C': F['peak_die_C'],
            'TA_peak_die_C':   T['peak_die_C'],
            'FCFS_mean_job_temp_C': F['mean_job_temp_C'],
            'TA_mean_job_temp_C':   T['mean_job_temp_C'],
            'FCFS_jobs_throttled': F['jobs_throttled'],
            'TA_jobs_throttled':   T['jobs_throttled'],
            'FCFS_throttle_gpu_s': F['throttle_gpu_s'],
            'TA_throttle_gpu_s':   T['throttle_gpu_s'],
            'FCFS_avg_exec_s': F['avg_exec_s'],
            'TA_avg_exec_s':   T['avg_exec_s'],
            'FCFS_makespan_s': F['makespan_s'],
            'TA_makespan_s':   T['makespan_s'],
            'FCFS_disp_avg_spread_C':    F['dispatch_avg_spread_C'],
            'TA_disp_avg_spread_C':      T['dispatch_avg_spread_C'],
            'FCFS_disp_pct_spread_gt5C': F['dispatch_pct_spread_gt5C'],
            'TA_disp_pct_spread_gt5C':   T['dispatch_pct_spread_gt5C'],
            'FCFS_disp_avg_rank':        F['dispatch_avg_rank_of_selected'],
            'TA_disp_avg_rank':          T['dispatch_avg_rank_of_selected'],
            'FCFS_disp_pct_coolest':     F['dispatch_pct_selected_coolest'],
            'TA_disp_pct_coolest':       T['dispatch_pct_selected_coolest'],
            'FCFS_disp_pct_hottest':     F['dispatch_pct_selected_hottest'],
            'TA_disp_pct_hottest':       T['dispatch_pct_selected_hottest'],
        }

    wide_headers = [
        'cooling_pct', 'nodes', 'n_jobs',
        'FCFS_peak_die_C', 'TA_peak_die_C',
        'FCFS_mean_job_temp_C', 'TA_mean_job_temp_C',
        'FCFS_jobs_throttled', 'TA_jobs_throttled',
        'FCFS_throttle_gpu_s', 'TA_throttle_gpu_s',
        'FCFS_avg_exec_s', 'TA_avg_exec_s',
        'FCFS_makespan_s', 'TA_makespan_s',
        'FCFS_disp_avg_spread_C', 'TA_disp_avg_spread_C',
        'FCFS_disp_pct_spread_gt5C', 'TA_disp_pct_spread_gt5C',
        'FCFS_disp_avg_rank', 'TA_disp_avg_rank',
        'FCFS_disp_pct_coolest', 'TA_disp_pct_coolest',
        'FCFS_disp_pct_hottest', 'TA_disp_pct_hottest',
    ]

    if 20 in Config.SWEEP_COOLING_PCT:
        rows_20 = [wide_row(n, 20) for n in sorted(Config.SWEEP_NODES)]
        write_csv(output_dir / "01_node_sweep_20pct.csv", wide_headers, rows_20)
    if 100 in Config.SWEEP_COOLING_PCT:
        rows_100 = [wide_row(n, 100) for n in sorted(Config.SWEEP_NODES)]
        write_csv(output_dir / "02_node_sweep_100pct.csv", wide_headers, rows_100)

    # Flat per-mode
    flat_headers = ['cell_id', 'nodes', 'cooling_pct', 'n_jobs', 'mode',
                    'makespan_s', 'avg_wait_s', 'avg_exec_s',
                    'peak_die_C', 'peak_sink_C',
                    'max_job_temp_C', 'mean_job_temp_C', 'avg_assign_temp_C',
                    'jobs_throttled', 'throttle_gpu_s',
                    'node_peak_die_max', 'node_peak_die_min',
                    'node_peak_die_mean', 'node_peak_die_std',
                    'dispatch_n', 'dispatch_avg_spread_C',
                    'dispatch_pct_spread_gt5C', 'dispatch_avg_rank_of_selected',
                    'dispatch_pct_selected_coolest', 'dispatch_pct_selected_hottest']
    flat_rows = []
    for (n, c) in cells:
        for mode in Config.SCHEDULERS:
            flat_rows.append(cell_records[(n, c)][mode]['summary'])
    write_csv(output_dir / "03_all_cells.csv", flat_headers, flat_rows)

    # Deltas (TA - FCFS only)
    delta_headers = ['cooling_pct', 'nodes', 'n_jobs',
                     'delta_peak_die_TA_minus_FCFS',
                     'delta_mean_job_temp_TA_minus_FCFS',
                     'delta_jobs_throttled_TA_minus_FCFS',
                     'delta_throttle_gpu_s_TA_minus_FCFS',
                     'delta_avg_exec_TA_minus_FCFS',
                     'delta_makespan_TA_minus_FCFS']
    delta_rows = []
    for (n, c) in cells:
        rec = cell_records[(n, c)]
        F = rec['STANDARD']['summary']
        T = rec['THERMAL_AWARE']['summary']
        delta_rows.append({
            'cooling_pct': c, 'nodes': n, 'n_jobs': rec['n_jobs'],
            'delta_peak_die_TA_minus_FCFS':         T['peak_die_C'] - F['peak_die_C'],
            'delta_mean_job_temp_TA_minus_FCFS':    T['mean_job_temp_C'] - F['mean_job_temp_C'],
            'delta_jobs_throttled_TA_minus_FCFS':   T['jobs_throttled'] - F['jobs_throttled'],
            'delta_throttle_gpu_s_TA_minus_FCFS':   T['throttle_gpu_s'] - F['throttle_gpu_s'],
            'delta_avg_exec_TA_minus_FCFS':         T['avg_exec_s'] - F['avg_exec_s'],
            'delta_makespan_TA_minus_FCFS':         T['makespan_s'] - F['makespan_s'],
        })
    write_csv(output_dir / "04_deltas.csv", delta_headers, delta_rows)

    # Per-node peaks
    if Config.EXPORT_PER_CELL_NODE_PEAKS:
        pn_headers = ['cell_id', 'nodes', 'cooling_pct', 'mode',
                      'node_id', 'peak_die_C', 'peak_sink_C']
        pn_rows = []
        for (n, c) in cells:
            cid = f"{n}n_{c}c"
            for mode in Config.SCHEDULERS:
                peaks_die  = cell_records[(n, c)][mode]['node_peak_die']
                peaks_sink = cell_records[(n, c)][mode]['node_peak_sink']
                for nid in range(n):
                    pn_rows.append({
                        'cell_id': cid, 'nodes': n, 'cooling_pct': c,
                        'mode': mode, 'node_id': nid,
                        'peak_die_C':  max(peaks_die[nid]),
                        'peak_sink_C': max(peaks_sink[nid]),
                    })
        write_csv(output_dir / "05_per_node_peaks.csv", pn_headers, pn_rows)

    # Per-dispatch evidence
    if Config.EXPORT_PER_DISPATCH_CSV and all_dispatch_rows:
        d_headers = ['cell_id', 'nodes', 'cooling_pct', 'mode',
                     'job_id', 'dispatch_tick', 'dispatch_s',
                     'n_candidates', 'cand_T_max', 'cand_T_min', 'cand_spread',
                     'selected_node', 'selected_T', 'rank_of_selected',
                     'was_coolest']
        write_csv(output_dir / "06_dispatch_log.csv", d_headers, all_dispatch_rows)

    # Metadata
    metadata = {
        'System_Configuration': {
            'script': Config.SCRIPT_NAME,
            'sweep_nodes':          Config.SWEEP_NODES,
            'sweep_cooling_pct':    Config.SWEEP_COOLING_PCT,
            'schedulers':           Config.SCHEDULERS,
            'n_jobs': Config.N_JOBS,
            'power_W_per_gpu':      Config.POWER_W,
            'job_duration_s':       Config.JOB_DURATION_S,
            'interarrival_s':       Config.INTERARRIVAL_S,
            'jitter_s':             Config.JITTER_S,
            'req_gpus':             Config.REQ_GPUS,
            'ambient_temp_C':       Config.AMBIENT_TEMP_C,
            'projection_power_W':   Config.PROJECTION_POWER,
            'projection_seconds':   Config.PROJECTION_SECONDS,
            'round_robin_excluded': True,
            'round_robin_note': (
                'RR was trialled separately (6 cells x 250 jobs). In this '
                'workload RR and THERMAL_AWARE produce identical schedules '
                'because thermal state is a pure function of recency. RR is '
                'excluded from the main sweep; documented in paper limitations.'
            ),
            'known_non_fixes': [
                'avg_temp_std_dev_C is averaged std dev, not pooled',
                'no post-workload thermal tail; peak is during-load only',
                'projection_horizon_400s_vs_job_300s (conservative)',
                '300W_constant_power (V100 SXM2 TDP stress test)',
                'no_preconditioned_heterogeneity_experiment',
            ],
        },
        'Cells': {
            f"{n}n_{c}c": {
                'nodes': n, 'cooling_pct': c, 'n_jobs': cell_records[(n, c)]['n_jobs'],
                **{m: cell_records[(n, c)][m]['agg'] for m in Config.SCHEDULERS},
            }
            for (n, c) in cells
        },
        'Sweep_runtime_sec': elapsed_sweep,
    }
    with open(output_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

    # --- Terminal summary tables ---
    def print_table(title, rows):
        print("\n" + "=" * 110)
        print(title)
        print("=" * 110)
        print(f"{'Nodes':>6} | "
              f"{'FCFS pk':>8} {'TA pk':>8} {'Δ pk':>8} | "
              f"{'FCFS thr':>9} {'TA thr':>7} | "
              f"{'FCFS rank':>10} {'TA rank':>8} | "
              f"{'FCFS hot%':>10} {'TA hot%':>8}")
        print("-" * 110)
        for r in rows:
            dpk = r['TA_peak_die_C'] - r['FCFS_peak_die_C']
            print(f"{r['nodes']:>6} | "
                  f"{r['FCFS_peak_die_C']:>8.2f} "
                  f"{r['TA_peak_die_C']:>8.2f} "
                  f"{dpk:>+8.2f} | "
                  f"{int(r['FCFS_jobs_throttled']):>9} "
                  f"{int(r['TA_jobs_throttled']):>7} | "
                  f"{r['FCFS_disp_avg_rank']:>10.2f} "
                  f"{r['TA_disp_avg_rank']:>8.2f} | "
                  f"{r['FCFS_disp_pct_hottest']:>9.1f}% "
                  f"{r['TA_disp_pct_hottest']:>7.1f}%")

    if 20 in Config.SWEEP_COOLING_PCT:
        print_table("SWEEP @ 20% cooling", rows_20)
    if 100 in Config.SWEEP_COOLING_PCT:
        print_table("SWEEP @ 100% cooling", rows_100)

    print("\n" + "=" * 78)
    print("INTERPRETATION GUIDE")
    print("=" * 78)
    print("  delta_peak_die_TA_minus_FCFS    : negative = TA runs cooler")
    print("  FCFS_disp_avg_rank              : 1 = coolest, N = hottest candidate")
    print("  FCFS_disp_pct_hottest           : % of dispatches where FCFS picked the")
    print("                                    hottest candidate (should be high)")
    print("  TA_disp_pct_hottest             : % where TA picked the hottest (should be 0)")
    print("  disp_pct_spread_gt5C            : % of dispatches where candidates differed")
    print("                                    by more than 5 C at decision time")

    elapsed = time.perf_counter() - start
    print(f"\n[*] Wall time: {str(timedelta(seconds=int(elapsed)))}")
    print(f"[*] Outputs  : {output_dir}")

    sys.stdout = sys.stdout.terminal


if __name__ == "__main__":
    main()