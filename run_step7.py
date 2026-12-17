
import pandas as pd

from causal_project import (
    COVARIATES,
    standardized_mean_difference,
    estimate_propensity_scores,
    trim_to_common_support,
    calculate_att_weights,
    weighted_standardized_mean_difference,
    plot_propensity_overlap,
    plot_love_plot,
)

# Load the randomized NSW dataset.
nsw = pd.read_csv("data/nsw_experimental.csv")

# Estimate propensity scores using both models.
scored, logistic_model, boosting_model = estimate_propensity_scores(nsw)

print("\n========== PROPENSITY SCORE RANGES ==========")
for column in ["ps_logit", "ps_gb"]:
    print(f"\n{column}")
    print(scored.groupby("treat")[column].agg(["min", "mean", "max"]))

# Check common support and calculate ATT weights.
results = {}

for model_name, ps_column in [
    ("Logistic regression", "ps_logit"),
    ("Gradient boosting", "ps_gb"),
]:
    print(f"\n========== {model_name.upper()} ==========")

    trimmed, lower, upper = trim_to_common_support(scored, ps_column)

    print(f"Common support: [{lower:.4f}, {upper:.4f}]")
    print(f"Rows before trimming: {len(scored)}")
    print(f"Rows after trimming: {len(trimmed)}")
    print("Remaining treatment counts:")
    print(trimmed["treat"].value_counts().sort_index())

    # Calculate ATT weights on the trimmed sample.
    weighted = calculate_att_weights(trimmed, ps_column)

    print(f"Weighted ATT: ${weighted['att']:.2f}")
    print(f"Maximum ATT weight: {weighted['max_weight']:.3f}")
    print(
        "Effective control sample size: "
        f"{weighted['effective_control_n']:.1f}"
    )

    # Compare covariate balance before and after weighting.
    before = standardized_mean_difference(trimmed)
    after = weighted_standardized_mean_difference(weighted["data"])

    print("\nAbsolute SMD before weighting:")
    print(before.abs().round(3))

    print("\nAbsolute SMD after weighting:")
    print(after.abs().round(3))

    print(f"Maximum |SMD| before: {before.abs().max():.3f}")
    print(f"Maximum |SMD| after: {after.abs().max():.3f}")

    results[model_name] = {
        "trimmed": trimmed,
        "before": before,
        "after": after,
    }

    # Save the propensity-score overlap chart.
    plot_propensity_overlap(
        scored,
        ps_column,
        f"outputs/report_evidence/part_a/05_overlap_{ps_column}.png",
    )

    # Save the balance chart.
    plot_love_plot(
        before,
        after,
        f"outputs/report_evidence/part_a/06_love_plot_{ps_column}.png",
    )

