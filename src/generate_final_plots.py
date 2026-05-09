import json
import os
import sys
from visualization import generate_all_publication_figures

def merge_results(res1, res2):
    """Deep merge two result dictionaries."""
    merged = res1.copy()
    for k, v in res2.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = merge_results(merged[k], v)
        else:
            merged[k] = v
    return merged

def main():
    results_dir = "results"
    output_dir = "/Users/sapthagirimiriyala/.gemini/antigravity/brain/32428a10-9081-4762-a01e-c1a9bb38fa95"
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load eMARL Gold Standard Results
    gold_res_path = os.path.join(results_dir, "gold_standard", "results_20251225_141553.json")
    if not os.path.exists(gold_res_path):
        print(f"Error: {gold_res_path} not found.")
        sys.exit(1)
    
    with open(gold_res_path, 'r') as f:
        gold_results = json.load(f)

    # 2. Load MARL Baseline Results
    baseline_res_path = os.path.join(results_dir, "baseline_comparison_results.json")
    if not os.path.exists(baseline_res_path):
        print(f"Error: {baseline_res_path} not found. Baseline experiment might still be running.")
        sys.exit(1)
    
    with open(baseline_res_path, 'r') as f:
        baseline_results = json.load(f)

    # 3. Merge results
    # Priority: baseline_results for comparison data, gold_results for phase histories
    combined_results = merge_results(gold_results, {"baseline_comparison": baseline_results})
    
    # Ensure phase1 data is easily accessible for high-res plotting
    if "phase1" in combined_results.get("phases", {}):
        combined_results["phase1"] = combined_results["phases"]["phase1"]

    # 4. Generate all high-fidelity figures
    print("Generating high-fidelity publication figures...")
    paths = generate_all_publication_figures(combined_results, output_dir=output_dir, show=False)
    
    print(f"\nSuccessfully generated {len(paths)} figures in {output_dir}/:")
    for p in paths:
        print(f" - {os.path.basename(p)}")

if __name__ == "__main__":
    main()
