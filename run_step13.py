import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INPUT = "outputs/report_evidence/part_b/14_uplift_predictions.csv"
OUT = "outputs/report_evidence/part_b"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(INPUT)

models = ["S-learner", "T-learner", "X-learner", "DR-learner"]
Y = df["actual_visit"].to_numpy()
W = df["treatment"].to_numpy()
propensity = 0.5

# ==================================================
# 1. QINI CURVES
# ==================================================

qini_results = []
plt.figure(figsize=(9, 6))

for model in models:
    ranked = df.sort_values(model, ascending=False).reset_index(drop=True)

    w = ranked["treatment"].to_numpy()
    y = ranked["actual_visit"].to_numpy()

    contributions = (
        w * y / propensity
        - (1 - w) * y / (1 - propensity)
    )

    cumulative_gain = np.cumsum(contributions)
    x = np.arange(1, len(ranked) + 1) / len(ranked)
    random_gain = x * cumulative_gain[-1]

    qini_area = np.trapezoid(cumulative_gain - random_gain, x)

    qini_results.append({
        "model": model,
        "qini_area": qini_area,
        "total_gain": cumulative_gain[-1]
    })

    plt.plot(x, cumulative_gain, label=model)

overall_gain = np.sum(
    W * Y / propensity
    - (1 - W) * Y / (1 - propensity)
)

plt.plot([0, 1], [0, overall_gain], "--", label="Random targeting")
plt.xlabel("Fraction of customers targeted")
plt.ylabel("Cumulative incremental visits")
plt.title("Qini curves - test set")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/15_qini_curves.png", dpi=200)
plt.close()

qini_results = pd.DataFrame(qini_results)
qini_results.to_csv(f"{OUT}/15_qini_scores.csv", index=False)

print("=== QINI RESULTS ===")
print(qini_results.to_string(index=False))

# ==================================================
# 2. DECILE CALIBRATION
# ==================================================

calibration_results = []

for model in models:
    ranked = df.copy()

    ranked["rank"] = ranked[model].rank(
        ascending=False, method="first"
    )

    ranked["decile"] = pd.qcut(
        ranked["rank"], 10, labels=False
    ) + 1

    for decile, group in ranked.groupby("decile"):
        treated = group[group["treatment"] == 1]
        control = group[group["treatment"] == 0]

        observed_uplift = (
            treated["actual_visit"].mean()
            - control["actual_visit"].mean()
        )

        calibration_results.append({
            "model": model,
            "decile": decile,
            "mean_predicted_uplift": group[model].mean(),
            "observed_uplift": observed_uplift,
            "customers": len(group)
        })

calibration = pd.DataFrame(calibration_results)
calibration.to_csv(f"{OUT}/16_decile_calibration.csv", index=False)

print("\n=== DECILE CALIBRATION ===")

for model in models:
    print(f"\n{model}")
    subset = calibration[calibration["model"] == model]
    print(
        subset[[
            "decile", "mean_predicted_uplift", "observed_uplift"
        ]].round(4).to_string(index=False)
    )

plt.figure(figsize=(9, 6))

for model in models:
    subset = calibration[calibration["model"] == model]
    plt.plot(
        subset["decile"],
        subset["observed_uplift"],
        marker="o",
        label=model
    )

plt.axhline(0, linestyle="--")
plt.xlabel("Predicted uplift decile (1 = highest)")
plt.ylabel("Observed treatment effect")
plt.title("Uplift calibration by decile - test set")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/16_decile_calibration.png", dpi=200)
plt.close()

# ==================================================
# 3. BUSINESS POLICY
# ==================================================

threshold = 0.02 / 0.60

def evaluate_policy(send):
    estimated_visits = np.mean(
        W * Y * send / propensity
        + (1 - W) * Y * (1 - send) / (1 - propensity)
    )

    proportion_sent = np.mean(send)
    net_value = 0.60 * estimated_visits - 0.02 * proportion_sent

    return estimated_visits, proportion_sent, net_value

policies = {
    "Send none": np.zeros(len(df)),
    "Send all": np.ones(len(df))
}

for model in models:
    policies[model] = (
        df[model].to_numpy() > threshold
    ).astype(float)

policy_results = []

for name, send in policies.items():
    visits, sent, net_value = evaluate_policy(send)

    policy_results.append({
        "policy": name,
        "proportion_sent": sent,
        "estimated_visits": visits,
        "estimated_net_value": net_value
    })

policy_results = pd.DataFrame(policy_results)
policy_results.to_csv(f"{OUT}/17_policy_results.csv", index=False)

print("\n=== BUSINESS POLICY RESULTS ===")
print("Uplift threshold:", round(threshold, 4))
print(policy_results.round(5).to_string(index=False))

print("\nAll evaluation files saved in:", OUT)