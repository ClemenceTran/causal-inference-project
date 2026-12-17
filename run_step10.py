
import pandas as pd
from scipy.stats import chisquare

# Load Hillstrom dataset
df = pd.read_csv("data/hillstrom.csv")

# Count customers in each experimental group
group_counts = df["segment"].value_counts()

# Expected counts for an equal 1:1:1 allocation
expected_count = len(df) / 3
expected_counts = [expected_count] * 3

# Make sure the observed counts use the same group order
observed_counts = group_counts.values

# Chi-square goodness-of-fit test
chi2, p_value = chisquare(
    f_obs=observed_counts,
    f_exp=expected_counts
)

print("\n========== SAMPLE RATIO MISMATCH (SRM) ==========")

print(f"Total customers: {len(df)}")

print("\nObserved group sizes:")
for group, count in group_counts.items():
    percentage = count / len(df) * 100
    print(f"{group}: {count} ({percentage:.2f}%)")

print("\nExpected group size:")
print(f"{expected_count:.2f} customers per group (33.33%)")

print("\nChi-square test:")
print(f"Chi-square statistic: {chi2:.4f}")
print(f"P-value: {p_value:.4f}")

print("\nInterpretation:")
if p_value < 0.05:
    print("SRM detected: the group proportions differ significantly.")
else:
    print("No significant SRM detected: the group proportions are consistent with equal allocation.")
