
import pandas as pd

from causal_project import (
    experimental_att,
    regression_adjusted_att
)

# Load the experimental NSW dataset
nsw = pd.read_csv("data/nsw_experimental.csv")

# Calculate average 1975 earnings by group
treated_mean = nsw.loc[nsw["treat"] == 1, "re75"].mean()
control_mean = nsw.loc[nsw["treat"] == 0, "re75"].mean()

# Unadjusted placebo test
placebo = experimental_att(nsw, outcome="re75")

# Regression-adjusted placebo test
adjusted = regression_adjusted_att(nsw, outcome="re75")

print("\n========== PLACEBO TEST: RE75 ==========")

print(f"Mean re75 (treated): ${treated_mean:.2f}")
print(f"Mean re75 (control): ${control_mean:.2f}")

print("\nUnadjusted placebo ATT:")
print(f"ATT: ${placebo['att']:.2f}")
print(f"Standard error: ${placebo['se']:.2f}")
print(
    f"95% CI: "
    f"[${placebo['ci_lower']:.2f}, ${placebo['ci_upper']:.2f}]"
)

print("\nRegression-adjusted placebo ATT:")
print(f"ATT: ${adjusted['att']:.2f}")
print(f"Standard error: ${adjusted['se']:.2f}")
print(
    f"95% CI: "
    f"[${adjusted['ci_lower']:.2f}, ${adjusted['ci_upper']:.2f}]"
)

print("\nInterpretation:")
if placebo["ci_lower"] <= 0 <= placebo["ci_upper"]:
    print("The unadjusted confidence interval includes zero.")
else:
    print("The unadjusted confidence interval does not include zero.")

if adjusted["ci_lower"] <= 0 <= adjusted["ci_upper"]:
    print("The adjusted confidence interval includes zero.")
else:
    print("The adjusted confidence interval does not include zero.")
