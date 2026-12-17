import os
import numpy as np
import pandas as pd
from scipy import stats

# Load data
df = pd.read_csv("data/hillstrom.csv")

OUT = "outputs/report_evidence/part_b"
os.makedirs(OUT, exist_ok=True)

# Check randomized group sizes
print("=== GROUP SIZES ===")
print(df["segment"].value_counts())

# Outcomes
outcomes = ["visit", "conversion", "spend"]
groups = ["Womens E-Mail", "Mens E-Mail", "No E-Mail"]

print("\n=== GROUP MEANS ===")
group_means = df.groupby("segment")[outcomes].mean().reindex(groups)
print(group_means)

group_means.to_csv(f"{OUT}/11_group_means.csv")

def welch_comparison(data, outcome, treatment_group, control_group):
    treated = data.loc[
        data["segment"] == treatment_group, outcome
    ].astype(float)

    control = data.loc[
        data["segment"] == control_group, outcome
    ].astype(float)

    effect = treated.mean() - control.mean()

    var_t = treated.var(ddof=1) / len(treated)
    var_c = control.var(ddof=1) / len(control)
    se = np.sqrt(var_t + var_c)

    df_welch = (var_t + var_c) ** 2 / (
        var_t**2 / (len(treated) - 1)
        + var_c**2 / (len(control) - 1)
    )

    critical = stats.t.ppf(0.975, df_welch)
    ci_lower = effect - critical * se
    ci_upper = effect + critical * se

    test = stats.ttest_ind(
        treated, control, equal_var=False
    )

    return {
        "outcome": outcome,
        "treatment": treatment_group,
        "control": control_group,
        "treatment_mean": treated.mean(),
        "control_mean": control.mean(),
        "effect": effect,
        "se": se,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": test.pvalue
    }


# Raw A/B comparisons
print("\n=== RAW A/B TEST RESULTS ===")
raw_results = []

for treatment_group in ["Womens E-Mail", "Mens E-Mail"]:
    for outcome in outcomes:
        result = welch_comparison(
            df, outcome, treatment_group, "No E-Mail"
        )
        raw_results.append(result)

raw_results = pd.DataFrame(raw_results)
print(raw_results.to_string(index=False))
raw_results.to_csv(f"{OUT}/12_raw_ab_results.csv", index=False)


# CUPED adjustment using pre-treatment history
def cuped_adjust(data, outcome, covariate="history"):
    x = data[covariate].astype(float)
    y = data[outcome].astype(float)

    theta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)

    adjusted = y - theta * (x - x.mean())

    return adjusted, theta


print("\n=== CUPED RESULTS: WOMEN'S EMAIL VS NO EMAIL ===")

cuped_results = []

comparison = df[
    df["segment"].isin(["Womens E-Mail", "No E-Mail"])
].copy()

for outcome in outcomes:
    adjusted, theta = cuped_adjust(comparison, outcome)

    comparison[f"{outcome}_cuped"] = adjusted

    raw = welch_comparison(
        comparison, outcome, "Womens E-Mail", "No E-Mail"
    )

    adjusted_result = welch_comparison(
        comparison,
        f"{outcome}_cuped",
        "Womens E-Mail",
        "No E-Mail"
    )

    raw_variance = comparison[outcome].var(ddof=1)
    adjusted_variance = comparison[f"{outcome}_cuped"].var(ddof=1)

    variance_reduction = (
        1 - adjusted_variance / raw_variance
    ) * 100

    cuped_results.append({
        "outcome": outcome,
        "theta": theta,
        "raw_effect": raw["effect"],
        "raw_se": raw["se"],
        "cuped_effect": adjusted_result["effect"],
        "cuped_se": adjusted_result["se"],
        "raw_variance": raw_variance,
        "cuped_variance": adjusted_variance,
        "variance_reduction_pct": variance_reduction,
        "cuped_ci_lower": adjusted_result["ci_lower"],
        "cuped_ci_upper": adjusted_result["ci_upper"],
        "cuped_p_value": adjusted_result["p_value"]
    })

cuped_results = pd.DataFrame(cuped_results)
print(cuped_results.to_string(index=False))
cuped_results.to_csv(f"{OUT}/13_cuped_results.csv", index=False)

print("\nSaved results in:", OUT)
