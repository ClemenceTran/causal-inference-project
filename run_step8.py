
import os
import pandas as pd

from causal_project import estimate_four_att, bootstrap_att

# Load NSW dataset
nsw = pd.read_csv("data/nsw_experimental.csv")

print("========== FOUR ATT ESTIMATORS ==========")

estimates = estimate_four_att(nsw)

for name, value in estimates.items():
    if isinstance(value, (int, float)):
        print(f"{name}: {value:.2f}")

print("\n========== BOOTSTRAP CONFIDENCE INTERVALS ==========")

summary, point_estimates = bootstrap_att(
    nsw,
    n_bootstrap=300,
    random_state=42
)

results = []

for name, values in summary.items():
    results.append({
        "Estimator": name,
        "ATT": values["att"],
        "95% CI lower": values["ci_lower"],
        "95% CI upper": values["ci_upper"],
        "Bootstrap SE": values["bootstrap_se"],
        "Successful samples": values["successful_bootstraps"]
    })

results_df = pd.DataFrame(results)

print(results_df.round(2).to_string(index=False))

os.makedirs("outputs/report_evidence/part_a", exist_ok=True)

results_df.to_csv(
    "outputs/report_evidence/part_a/07_four_att_estimators.csv",
    index=False
)

print("\nResults saved successfully.")
