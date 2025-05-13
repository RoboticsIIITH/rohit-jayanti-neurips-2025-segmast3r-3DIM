import json
import pandas as pd

run_name = "stride_50_ours_office4_sweep_run_outputs"
RESULTS_FILE = f"/scratch2/public_scratch/toponav/indoor-topo-loc/exps/swayam/{run_name}/sweep_results.json"
TOP_K = 10 # Number of top configurations to display

def analyze_results(results_file=RESULTS_FILE, top_k=TOP_K):
    """Loads sweep results, analyzes them, and prints top-k configurations for each metric."""
    try:
        with open(results_file, 'r') as f:
            results_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Results file '{results_file}' not found.")
        print("Please run the sweep.py script first to generate results.")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from '{results_file}'. The file might be corrupted or empty.")
        return

    if not results_data:
        print("No results found in the file.")
        return

    df = pd.DataFrame(results_data)

    # Filter out entries where main.py or evaluation might have failed
    successful_runs = df[df['status'] == 'success'].copy() # Use .copy() to avoid SettingWithCopyWarning
    
    if successful_runs.empty:
        print("No successful runs found in the results. All runs may have failed or had errors.")
        # Print some info about failures if any
        failed_runs = df[df['status'] != 'success']
        if not failed_runs.empty:
            print(f"\n--- Overview of Failed/Error Runs ({len(failed_runs)} entries) ---")
            print(failed_runs[['sim_thresh', 'alpha', 'tau', 'status']].head())
        return

    # Ensure metric columns are numeric
    metric_cols = ['AP', 'AP25', 'AP50']
    for col in metric_cols:
        successful_runs[col] = pd.to_numeric(successful_runs[col], errors='coerce')

    print(f"Total successful evaluation runs: {len(successful_runs)}")
    print(f"Number of unique (sim_thresh, alpha) map configurations: {len(successful_runs.groupby(['sim_thresh', 'alpha']))}")

    print(f"\n--- Top {top_k} Configurations by Metric ---")

    for metric in metric_cols:
        print(f"\n--- Top {top_k} by {metric} ---")
        top_configs = successful_runs.sort_values(by=metric, ascending=False).head(top_k)
        print(top_configs[['sim_thresh', 'alpha', 'tau', metric]])

    # You can add more detailed analysis or plotting here if needed
    # For example, finding the best tau for each (sim_thresh, alpha) pair:
    # best_tau_per_config = successful_runs.loc[successful_runs.groupby(['sim_thresh', 'alpha'])['AP'].idxmax()]
    # print("\n--- Best Tau for each (sim_thresh, alpha) based on AP ---")
    # print(best_tau_per_config[['sim_thresh', 'alpha', 'tau', 'AP', 'AP25', 'AP50']])

if __name__ == "__main__":
    analyze_results() 