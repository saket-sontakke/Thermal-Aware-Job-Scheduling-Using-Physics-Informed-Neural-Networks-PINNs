"""
===============================================================================
Script Name: 08_slurm_compute_distribution_analysis.py
Description: Ingests the MIT Supercloud Slurm accounting log (parquet) and 
             labelled DNN workload mappings (labelled_jobids.parquet).
             Decodes TRES allocations (CPUs, GPUs, Memory), maps AI/ML/DL models
             to compute execution targets (CPU vs GPU), and computes comprehensive
             compute distribution statistics across all models and cluster partitions.
===============================================================================
"""

import sys
import time
import warnings
import json
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import concurrent.futures
from datetime import timedelta

# --- 1. CONFIGURATION ---
warnings.filterwarnings('ignore')

N_CORES = 8             # Default cores for parallel processing
GENERATES_FILES = True  # Exports aggregated summary tables as CSV
CREATE_DATA_SYMLINK = False

# Mapping from tres-mapping.txt
TRES_MAP = {
    1: 'cpus',
    2: 'mem_mb',
    3: 'energy',
    4: 'nodes',
    5: 'billing',
    6: 'fs',
    7: 'vmem',
    8: 'pages',
    1001: 'gpu_tesla',
    1002: 'gpu_volta'
}

# Slurm Log Column Definitions
COL_JOB_ID       = 'id_job'
COL_NODELIST     = 'nodelist'
COL_PARTITION    = 'partition'
COL_JOB_TYPE     = 'job_type'
COL_STATE        = 'state'
COL_TIME_SUBMIT  = 'time_submit'
COL_TIME_START   = 'time_start'
COL_TIME_END     = 'time_end'
COL_TRES_ALLOC   = 'tres_alloc'
COL_TRES_REQ     = 'tres_req'


# --- 2. TERMINAL LOGGING UTILITY ---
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


# --- 3. WORKER & PARSING FUNCTIONS ---
def parse_tres_string(tres_str):
    """
    Parses a Slurm TRES string formatted as '1=20,2=170000,4=1,5=20'
    Returns a dictionary with resource names and numeric values.
    """
    res = {
        'cpus': 0,
        'mem_mb': 0.0,
        'nodes': 0,
        'gpu_tesla': 0,
        'gpu_volta': 0,
        'gpu_total': 0
    }
    if pd.isna(tres_str) or not str(tres_str).strip():
        return res
    
    try:
        entries = str(tres_str).split(',')
        for entry in entries:
            if '=' in entry:
                k_str, v_str = entry.split('=', 1)
                k_int = int(k_str.strip())
                v_float = float(v_str.strip())
                
                if k_int == 1:
                    res['cpus'] = int(v_float)
                elif k_int == 2:
                    res['mem_mb'] = float(v_float)
                elif k_int == 4:
                    res['nodes'] = int(v_float)
                elif k_int == 1001:
                    res['gpu_tesla'] = int(v_float)
                    res['gpu_total'] += int(v_float)
                elif k_int == 1002:
                    res['gpu_volta'] = int(v_float)
                    res['gpu_total'] += int(v_float)
    except Exception:
        pass
        
    return res


def process_chunk(df_chunk):
    """
    Worker function to process a batch/chunk of dataframe rows.
    """
    parsed_alloc = df_chunk[COL_TRES_ALLOC].apply(parse_tres_string)
    alloc_df = pd.DataFrame(list(parsed_alloc), index=df_chunk.index)
    
    # Compute Durations
    runtime_sec = (df_chunk[COL_TIME_END] - df_chunk[COL_TIME_START]).clip(lower=0)
    wait_time_sec = (df_chunk[COL_TIME_START] - df_chunk[COL_TIME_SUBMIT]).clip(lower=0)
    
    alloc_df['id_job'] = df_chunk[COL_JOB_ID].astype(np.int64)
    alloc_df['runtime_hours'] = runtime_sec / 3600.0
    alloc_df['wait_time_hours'] = wait_time_sec / 3600.0
    alloc_df['core_hours'] = alloc_df['cpus'] * alloc_df['runtime_hours']
    alloc_df['gpu_hours'] = alloc_df['gpu_total'] * alloc_df['runtime_hours']
    alloc_df['volta_gpu_hours'] = alloc_df['gpu_volta'] * alloc_df['runtime_hours']
    alloc_df['node_hours'] = alloc_df['nodes'] * alloc_df['runtime_hours']
    
    alloc_df['partition'] = df_chunk[COL_PARTITION].astype(str)
    alloc_df['job_type'] = df_chunk[COL_JOB_TYPE].astype(str) if COL_JOB_TYPE in df_chunk.columns else 'UNKNOWN'
    alloc_df['state'] = df_chunk[COL_STATE].astype(str) if COL_STATE in df_chunk.columns else 'UNKNOWN'
    
    return alloc_df


# --- 4. MAIN EXECUTION ---
def main():
    # --- Path Resolution ---
    script_path = Path(__file__).resolve()
    global script_name
    script_name = script_path.stem
    
    project_root = script_path.parent.parent.parent
    scripts_dir = script_path.parent.parent
    
    # Input Data Paths
    data_dir = project_root / "Capstone" / "Implementation" / "data" / "mit-supercloud-dataset"
    if not data_dir.exists():
        data_dir = project_root / "data" / "mit-supercloud-dataset"
        
    slurm_file = data_dir / "slurm-log.parquet"
    labelled_file = data_dir / "labelled_jobids.parquet"
    
    # Specific Output Routing: outputs/01_data_preprocessing/08_script_name_folder
    outputs_base_dir = scripts_dir / "outputs" / "01_data_preprocessing"
    log_dir = outputs_base_dir / f"{script_name}_output"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # --- Initialize Dual Logging ---
    log_path = log_dir / f"{script_name}_terminal_output.txt"
    sys.stdout = DualLogger(log_path)
    
    # --- START TIMER ---
    start_time = time.perf_counter()
    
    print("=" * 80)
    print(f"--- STARTING: {script_name.upper()} ---")
    print("=" * 80)
    print(f"[*] Slurm Log Path       : {slurm_file}")
    print(f"[*] Labelled JobIDs Path : {labelled_file}")
    print(f"[*] Output Directory     : {log_dir}")
    
    if not slurm_file.exists():
        print(f"[ERROR] Slurm log file not found at: {slurm_file}")
        sys.stdout = sys.stdout.terminal
        return

    # --- Step 1: Ingest Raw Data ---
    print(f"\n[1/5] Loading Slurm Parquet Data...")
    df_slurm = pd.read_parquet(slurm_file)
    total_jobs = len(df_slurm)
    print(f"  -> Total Slurm Records: {total_jobs:,}")

    # --- Step 2: Parallel TRES & Resource Processing ---
    print(f"\n[2/5] Processing TRES allocations and computing durations with {N_CORES} cores...")
    chunk_size = int(np.ceil(total_jobs / (N_CORES * 4)))
    chunks = [df_slurm.iloc[i:i + chunk_size] for i in range(0, total_jobs, chunk_size)]
    
    processed_dfs = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=N_CORES) as executor:
        futures = [executor.submit(process_chunk, chunk) for chunk in chunks]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(chunks), desc="Processing Slurm Chunks", unit="chunk"):
            processed_dfs.append(future.result())

    slurm_results = pd.concat(processed_dfs, ignore_index=True)
    del df_slurm, processed_dfs

    # --- Step 3: Labelled AI/ML/DL Workload Analysis ---
    print(f"\n[3/5] Ingesting and Mapping Labelled DNN Models (`labelled_jobids.parquet`)...")
    if labelled_file.exists():
        df_labelled = pd.read_parquet(labelled_file)
        
        # Identify model and jobid column names defensively
        id_col = 'id_job' if 'id_job' in df_labelled.columns else df_labelled.columns[0]
        model_col = 'model' if 'model' in df_labelled.columns else df_labelled.columns[1]
        
        df_labelled[id_col] = df_labelled[id_col].astype(np.int64)
        df_labelled = df_labelled.rename(columns={id_col: 'id_job', model_col: 'model'})
        
        print(f"  -> Total Labelled AI/ML Records: {len(df_labelled):,}")
        
        # Merge with processed slurm statistics
        merged_models = pd.merge(df_labelled, slurm_results, on='id_job', how='inner')
        merged_models['execution_target'] = np.where(merged_models['gpu_total'] > 0, 'GPU-Accelerated', 'CPU-Only')
        
        # Model-Wise Compute Distribution Aggregation
        model_summary = merged_models.groupby('model').agg(
            total_jobs=('id_job', 'count'),
            gpu_jobs=('gpu_total', lambda x: (x > 0).sum()),
            cpu_jobs=('gpu_total', lambda x: (x == 0).sum()),
            gpu_job_pct=('gpu_total', lambda x: ((x > 0).sum() / len(x)) * 100.0),
            total_core_hours=('core_hours', 'sum'),
            total_gpu_hours=('gpu_hours', 'sum'),
            total_volta_gpu_hours=('volta_gpu_hours', 'sum'),
            mean_gpus_per_job=('gpu_total', 'mean'),
            mean_cpus_per_job=('cpus', 'mean'),
            mean_mem_gb=('mem_mb', lambda x: (x / 1024.0).mean()),
            mean_runtime_min=('runtime_hours', lambda x: (x * 60).mean()),
            median_runtime_min=('runtime_hours', lambda x: (x * 60).median())
        ).reset_index().sort_values(by='total_jobs', ascending=False)
        
        # Execution Target Breakdown across all labelled models
        target_summary = merged_models.groupby(['model', 'execution_target', 'partition']).agg(
            job_count=('id_job', 'count'),
            total_core_hours=('core_hours', 'sum'),
            total_gpu_hours=('gpu_hours', 'sum')
        ).reset_index()
        
    else:
        print(f"[!] Warning: `labelled_jobids.parquet` not found at {labelled_file}. Skipping model mapping.")
        model_summary = pd.DataFrame()
        target_summary = pd.DataFrame()
        merged_models = pd.DataFrame()

    # --- Step 4: Cluster-Wide Global Distribution Statistics ---
    print(f"\n[4/5] Computing Global Cluster Compute Distribution Statistics...")
    total_core_hours = slurm_results['core_hours'].sum()
    total_gpu_hours = slurm_results['gpu_hours'].sum()
    total_volta_hours = slurm_results['volta_gpu_hours'].sum()
    total_node_hours = slurm_results['node_hours'].sum()
    
    total_gpu_jobs = (slurm_results['gpu_total'] > 0).sum()
    total_cpu_only_jobs = total_jobs - total_gpu_jobs
    
    # 1. By Partition
    partition_summary = slurm_results.groupby('partition').agg(
        total_jobs=('cpus', 'count'),
        total_core_hours=('core_hours', 'sum'),
        total_gpu_hours=('gpu_hours', 'sum'),
        total_volta_hours=('volta_gpu_hours', 'sum'),
        mean_cpus_per_job=('cpus', 'mean'),
        median_cpus_per_job=('cpus', 'median'),
        mean_runtime_min=('runtime_hours', lambda x: (x * 60).mean()),
        median_runtime_min=('runtime_hours', lambda x: (x * 60).median())
    ).reset_index()

    # 2. GPU Allocation Breakdown
    gpu_dist = slurm_results['gpu_total'].value_counts().sort_index().reset_index()
    gpu_dist.columns = ['gpus_allocated', 'job_count']
    gpu_dist['pct_of_total_jobs'] = (gpu_dist['job_count'] / total_jobs) * 100.0

    # --- Step 5: Save Reports & Artifacts ---
    if GENERATES_FILES:
        print(f"\n[5/5] Saving detailed outputs to: {log_dir}")
        partition_summary.to_csv(log_dir / "compute_distribution_by_partition.csv", index=False)
        gpu_dist.to_csv(log_dir / "gpu_allocation_distribution.csv", index=False)
        
        if not model_summary.empty:
            model_summary.to_csv(log_dir / "ai_ml_model_compute_distribution.csv", index=False)
            target_summary.to_csv(log_dir / "ai_ml_model_target_breakdown.csv", index=False)
            merged_models[['id_job', 'model', 'execution_target', 'partition', 'cpus', 'gpu_total', 'gpu_volta', 'runtime_hours', 'core_hours', 'gpu_hours']].to_csv(log_dir / "labelled_jobs_mapped_telemetry.csv", index=False)
        
        overall_metrics = {
            "total_jobs_analyzed": int(total_jobs),
            "cpu_only_jobs": int(total_cpu_only_jobs),
            "gpu_accelerated_jobs": int(total_gpu_jobs),
            "gpu_job_percentage": float((total_gpu_jobs / total_jobs) * 100.0),
            "total_cpu_core_hours": float(total_core_hours),
            "total_gpu_hours": float(total_gpu_hours),
            "total_volta_gpu_hours": float(total_volta_hours),
            "total_node_hours": float(total_node_hours),
            "mean_job_runtime_minutes": float((slurm_results['runtime_hours'] * 60).mean()),
            "median_job_runtime_minutes": float((slurm_results['runtime_hours'] * 60).median())
        }
        with open(log_dir / "global_compute_metrics.json", "w") as f:
            json.dump(overall_metrics, f, indent=4)

    # --- Terminal Display ---
    print("\n" + "=" * 80)
    print("                      GLOBAL CLUSTER COMPUTE METRICS                   ")
    print("=" * 80)
    print(f"Total Jobs Analyzed           : {total_jobs:,}")
    print(f"CPU-Only Jobs                 : {total_cpu_only_jobs:,} ({(total_cpu_only_jobs/total_jobs)*100:.2f}%)")
    print(f"GPU-Accelerated Jobs          : {total_gpu_jobs:,} ({(total_gpu_jobs/total_jobs)*100:.2f}%)")
    print(f"Total CPU Core-Hours          : {total_core_hours:,.2f} hrs")
    print(f"Total GPU-Hours               : {total_gpu_hours:,.2f} hrs")
    print(f"Total Volta V100 GPU-Hours    : {total_volta_hours:,.2f} hrs")
    print(f"Total Node-Hours              : {total_node_hours:,.2f} hrs")
    print(f"Mean Job Runtime              : {(slurm_results['runtime_hours'] * 60).mean():.2f} mins")
    print(f"Median Job Runtime            : {(slurm_results['runtime_hours'] * 60).median():.2f} mins")

    if not model_summary.empty:
        print("\n" + "=" * 80)
        print("          LABELLED AI / ML / DL WORKLOAD COMPUTE DISTRIBUTION          ")
        print("=" * 80)
        print(model_summary.to_string(index=False))

    print("\n" + "-" * 80)
    print("COMPUTE DISTRIBUTION BY PARTITION")
    print("-" * 80)
    print(partition_summary.to_string(index=False))

    print("\n" + "-" * 80)
    print("GPU ALLOCATION DISTRIBUTION (Number of GPUs per Job)")
    print("-" * 80)
    print(gpu_dist.to_string(index=False))

    # --- END TIMER & CALCULATE ---
    end_time = time.perf_counter()
    elapsed_seconds = end_time - start_time
    formatted_time = str(timedelta(seconds=int(elapsed_seconds)))

    print("\n" + "=" * 80)
    print("=== EXECUTION COMPLETE ===")
    print(f"Total Time      : {formatted_time}")
    print(f"Outputs saved to: {log_dir}")
    print("=" * 80)

    sys.stdout = sys.stdout.terminal


if __name__ == "__main__":
    main()