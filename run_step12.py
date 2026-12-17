import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import GradientBoostingRegressor

# --------------------------------------------------
# 1. Load and prepare the experiment
# --------------------------------------------------

df = pd.read_csv("data/hillstrom.csv")

df = df[
    df["segment"].isin(["Womens E-Mail", "No E-Mail"])
].copy()

df["treatment"] = (
    df["segment"] == "Womens E-Mail"
).astype(int)

outcome = "visit"

numeric_features = [
    "recency", "history", "mens", "womens", "newbie"
]

categorical_features = [
    "history_segment", "zip_code", "channel"
]

features = numeric_features + categorical_features

X = df[features]
y = df[outcome]
w = df["treatment"]

X_train, X_test, y_train, y_test, w_train, w_test = (
    train_test_split(
        X, y, w,
        test_size=0.30,
        random_state=42,
        stratify=w
    )
)

print("Training rows:", len(X_train))
print("Test rows:", len(X_test))
print("Treatment rate in training:", round(w_train.mean(), 4))
print("Treatment rate in test:", round(w_test.mean(), 4))


# --------------------------------------------------
# 2. Reusable gradient boosting model
# --------------------------------------------------

def make_model(include_treatment=False):
    model_numeric = numeric_features.copy()
    if include_treatment:
        model_numeric.append("treatment")

    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", model_numeric),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    return make_pipeline(
        preprocessing,
        GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            random_state=42
        )
    )


# --------------------------------------------------
# 3. S-learner
# One model with treatment as an input
# --------------------------------------------------

X_train_s = X_train.copy()
X_train_s["treatment"] = w_train

X_test_1 = X_test.copy()
X_test_1["treatment"] = 1

X_test_0 = X_test.copy()
X_test_0["treatment"] = 0

s_model = make_model(include_treatment=True)
s_model.fit(X_train_s, y_train)

tau_s = (
    s_model.predict(X_test_1)
    - s_model.predict(X_test_0)
)


# --------------------------------------------------
# 4. T-learner
# Separate models for treatment and control
# --------------------------------------------------

treated_mask = w_train == 1
control_mask = w_train == 0

model_1 = make_model()
model_0 = make_model()

model_1.fit(
    X_train.loc[treated_mask],
    y_train.loc[treated_mask]
)

model_0.fit(
    X_train.loc[control_mask],
    y_train.loc[control_mask]
)

mu1_test = model_1.predict(X_test)
mu0_test = model_0.predict(X_test)

tau_t = mu1_test - mu0_test


# --------------------------------------------------
# 5. X-learner
# Impute treatment effects in each group
# --------------------------------------------------

# Predict counterfactual outcomes for each treatment group
# using the outcome model trained on the opposite group.

mu0_for_treated = model_0.predict(
    X_train.loc[treated_mask]
)

mu1_for_control = model_1.predict(
    X_train.loc[control_mask]
)

# Imputed treatment effects
d1 = (
    y_train.loc[treated_mask].to_numpy()
    - mu0_for_treated
)

d0 = (
    mu1_for_control
    - y_train.loc[control_mask].to_numpy()
)

effect_model_1 = make_model()
effect_model_0 = make_model()

effect_model_1.fit(
    X_train.loc[treated_mask], d1
)

effect_model_0.fit(
    X_train.loc[control_mask], d0
)

tau1_x = effect_model_1.predict(X_test)
tau0_x = effect_model_0.predict(X_test)

# Experimental treatment probability
propensity = w_train.mean()

tau_x = (
    propensity * tau0_x
    + (1 - propensity) * tau1_x
)



# --------------------------------------------------
# 6. DR-learner
# Cross-fitted doubly robust pseudo-outcome
# --------------------------------------------------

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

mu1_oof_all = np.empty(len(X_train))
mu0_oof_all = np.empty(len(X_train))

for fit_idx, val_idx in kf.split(X_train):

    X_fit = X_train.iloc[fit_idx]
    X_val = X_train.iloc[val_idx]

    y_fit = y_train.iloc[fit_idx]
    w_fit = w_train.iloc[fit_idx].to_numpy()

    treated_fit = w_fit == 1
    control_fit = w_fit == 0

    model_1_fold = make_model()
    model_0_fold = make_model()

    model_1_fold.fit(
        X_fit.iloc[treated_fit],
        y_fit.iloc[treated_fit]
    )

    model_0_fold.fit(
        X_fit.iloc[control_fit],
        y_fit.iloc[control_fit]
    )

    mu1_oof_all[val_idx] = model_1_fold.predict(X_val)
    mu0_oof_all[val_idx] = model_0_fold.predict(X_val)

w_array = w_train.to_numpy()
y_array = y_train.to_numpy()

dr_score = (
    mu1_oof_all - mu0_oof_all
    + w_array * (y_array - mu1_oof_all) / propensity
    - (1 - w_array) * (y_array - mu0_oof_all)
    / (1 - propensity)
)

dr_model = make_model()
dr_model.fit(X_train, dr_score)

tau_dr = dr_model.predict(X_test)

# --------------------------------------------------
# 7. Save test-set uplift predictions
# --------------------------------------------------

results = pd.DataFrame({
    "actual_visit": y_test.to_numpy(),
    "treatment": w_test.to_numpy(),
    "S-learner": tau_s,
    "T-learner": tau_t,
    "X-learner": tau_x,
    "DR-learner": tau_dr
})

os.makedirs(
    "outputs/report_evidence/part_b",
    exist_ok=True
)

path = "outputs/report_evidence/part_b/14_uplift_predictions.csv"
results.to_csv(path, index=False)

print("\n=== UPLIFT MODEL SUMMARY ===")

for name in ["S-learner", "T-learner", "X-learner", "DR-learner"]:
    print(
        f"{name}: mean={results[name].mean():.5f}, "
        f"std={results[name].std():.5f}, "
        f"min={results[name].min():.5f}, "
        f"max={results[name].max():.5f}"
    )

print("\nSaved:", path)
