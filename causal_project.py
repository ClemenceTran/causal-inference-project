
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


from scipy.stats import chisquare

from sklearn.model_selection import train_test_split, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import GradientBoostingRegressor

# ============================================================
# COMMON CONFIGURATION
# ============================================================

COVARIATES = [
    "age", "educ", "black", "hisp",
    "marr", "nodegree", "re74", "re75"
]


# ============================================================
# PART A - EXPERIMENTAL BENCHMARK
# ============================================================

def experimental_att(data, outcome="re78", treatment="treat"):
    treated = data.loc[data[treatment] == 1, outcome].dropna()
    control = data.loc[data[treatment] == 0, outcome].dropna()

    att = treated.mean() - control.mean()

    a = treated.var(ddof=1) / len(treated)
    b = control.var(ddof=1) / len(control)

    se = np.sqrt(a + b)

    df = (a + b) ** 2 / (
        a**2 / (len(treated) - 1)
        + b**2 / (len(control) - 1)
    )

    critical = stats.t.ppf(0.975, df)

    return {
        "att": att,
        "se": se,
        "ci_lower": att - critical * se,
        "ci_upper": att + critical * se,
        "n_treated": len(treated),
        "n_control": len(control)
    }


# ============================================================
# REGRESSION ADJUSTMENT
# ============================================================


def regression_adjusted_att(
    df,
    outcome="re78",
    treatment="treat",
    covariates=None
):
    if covariates is None:
        covariates = COVARIATES.copy()

    # Do not use the outcome itself as a predictor.
    covariates = [
        col for col in covariates
        if col != outcome and col != treatment
    ]

    # Keep only the treatment and valid pre-treatment covariates.
    X = df[[treatment] + covariates].copy()
    X = sm.add_constant(X)

    # Use a Series for the outcome.
    y = df[outcome]

    model = sm.OLS(y, X).fit()

    ci = model.conf_int().loc[treatment]

    return {
        "att": float(model.params[treatment]),
        "se": float(model.bse[treatment]),
        "ci_lower": float(ci.iloc[0]),
        "ci_upper": float(ci.iloc[1]),
        "p_value": float(model.pvalues[treatment])
    }

# ============================================================
# COVARIATE BALANCE
# ============================================================

def standardized_mean_difference(
    data, covariates=None, treatment="treat"
):
    if covariates is None:
        covariates = COVARIATES

    treated = data.loc[data[treatment] == 1, covariates]
    control = data.loc[data[treatment] == 0, covariates]

    results = {}

    for column in covariates:
        mean_t = treated[column].mean()
        mean_c = control[column].mean()

        var_t = treated[column].var(ddof=1)
        var_c = control[column].var(ddof=1)

        pooled_sd = np.sqrt((var_t + var_c) / 2)

        results[column] = (
            (mean_t - mean_c) / pooled_sd if pooled_sd > 0 else 0.0
        )

    return pd.Series(results, name="SMD")


# ============================================================
# NSW VS CPS - SELECTION BIAS
# ============================================================

def naive_cps_comparison(
    nsw, cps, outcome="re78", treatment="treat"
):
    treated = nsw.loc[nsw[treatment] == 1, outcome].dropna()
    controls = cps.loc[cps[treatment] == 0, outcome].dropna()

    treated_mean = treated.mean()
    control_mean = controls.mean()

    naive_att = treated_mean - control_mean

    experimental = (
        nsw.loc[nsw[treatment] == 1, outcome].mean()
        - nsw.loc[nsw[treatment] == 0, outcome].mean()
    )

    return {
        "treated_mean": treated_mean,
        "control_mean": control_mean,
        "naive_att": naive_att,
        "experimental_att": experimental,
        "selection_bias": naive_att - experimental,
        "n_treated": len(treated),
        "n_controls": len(controls)
    }


# ============================================================
# PROPENSITY SCORE MODELS
# ============================================================

def estimate_propensity_scores(data, covariates=None):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import GradientBoostingClassifier

    if covariates is None:
        covariates = COVARIATES

    clean = data.dropna(subset=["treat"] + covariates).copy()

    X = clean[covariates]
    treatment = clean["treat"].astype(int)

    logistic = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42)
    )
    logistic.fit(X, treatment)
    clean["ps_logit"] = logistic.predict_proba(X)[:, 1]

    boosting = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.03,
        max_depth=2,
        random_state=42
    )
    boosting.fit(X, treatment)
    clean["ps_gb"] = boosting.predict_proba(X)[:, 1]

    return clean, logistic, boosting


def trim_to_common_support(data, ps_column):
    treated = data.loc[data["treat"] == 1, ps_column]
    control = data.loc[data["treat"] == 0, ps_column]

    lower = max(treated.min(), control.min())
    upper = min(treated.max(), control.max())

    trimmed = data[data[ps_column].between(lower, upper)].copy()

    return trimmed, lower, upper


# ============================================================
# ATT WEIGHTING
# ============================================================

def calculate_att_weights(data, ps_column):
    result = data.copy()

    ps = result[ps_column].clip(0.001, 0.999)

    result["att_weight"] = np.where(
        result["treat"] == 1,
        1.0,
        ps / (1.0 - ps)
    )

    treated = result[result["treat"] == 1]
    control = result[result["treat"] == 0]

    treated_mean = np.average(
        treated["re78"], weights=treated["att_weight"]
    )
    control_mean = np.average(
        control["re78"], weights=control["att_weight"]
    )

    effective_n = (
        control["att_weight"].sum() ** 2
        / (control["att_weight"] ** 2).sum()
    )

    return {
        "att": treated_mean - control_mean,
        "treated_weighted_mean": treated_mean,
        "control_weighted_mean": control_mean,
        "n_treated": len(treated),
        "n_control": len(control),
        "max_weight": result["att_weight"].max(),
        "effective_control_n": effective_n,
        "data": result
    }


def weighted_standardized_mean_difference(
    data, covariates=None, treatment="treat", weight="att_weight"
):
    if covariates is None:
        covariates = COVARIATES

    treated = data[data[treatment] == 1]
    control = data[data[treatment] == 0]

    results = {}

    for column in covariates:
        wt = treated[weight].to_numpy()
        wc = control[weight].to_numpy()

        xt = treated[column].to_numpy()
        xc = control[column].to_numpy()

        mean_t = np.average(xt, weights=wt)
        mean_c = np.average(xc, weights=wc)

        var_t = np.average((xt - mean_t) ** 2, weights=wt)
        var_c = np.average((xc - mean_c) ** 2, weights=wc)

        pooled_sd = np.sqrt((var_t + var_c) / 2)

        results[column] = (
            (mean_t - mean_c) / pooled_sd if pooled_sd > 0 else 0.0
        )

    return pd.Series(results, name="Weighted SMD")


# ============================================================
# PROPENSITY SCORE PLOTS
# ============================================================

def plot_propensity_overlap(data, ps_column, output_path):
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    plt.figure(figsize=(8, 5))

    plt.hist(
        data.loc[data["treat"] == 1, ps_column],
        bins=25, alpha=0.55, density=True, label="Treated"
    )
    plt.hist(
        data.loc[data["treat"] == 0, ps_column],
        bins=25, alpha=0.55, density=True, label="Control"
    )

    plt.xlabel("Estimated propensity score")
    plt.ylabel("Density")
    plt.title(f"Propensity score overlap: {ps_column}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.show()
    plt.close()


def plot_love_plot(before_smd, after_smd, output_path):
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    covariates = list(before_smd.index)
    y = np.arange(len(covariates))

    plt.figure(figsize=(8, 5))

    plt.scatter(
        np.abs(before_smd.values), y,
        label="Before weighting", marker="o"
    )
    plt.scatter(
        np.abs(after_smd.values), y,
        label="After weighting", marker="s"
    )

    plt.axvline(0.1, linestyle="--", label="SMD = 0.1")

    plt.yticks(y, covariates)
    plt.xlabel("Absolute standardized mean difference")
    plt.title("Covariate balance before and after ATT weighting")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.show()
    plt.close()


# ============================================================
# STEP 8 - PROPENSITY SCORE FITTING AND COMMON SUPPORT
# ============================================================

def _fit_ps_and_trim(data, covariates=None):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    if covariates is None:
        covariates = COVARIATES

    clean = data.dropna(
        subset=["treat", "re78"] + covariates
    ).copy()

    X = clean[covariates]
    treatment = clean["treat"].astype(int)

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42)
    )

    model.fit(X, treatment)
    clean["ps"] = model.predict_proba(X)[:, 1]

    treated_ps = clean.loc[clean["treat"] == 1, "ps"]
    control_ps = clean.loc[clean["treat"] == 0, "ps"]

    lower = max(treated_ps.min(), control_ps.min())
    upper = min(treated_ps.max(), control_ps.max())

    clean = clean[clean["ps"].between(lower, upper)].copy()

    return clean


# ============================================================
# STEP 8 - FOUR ATT ESTIMATORS
# ============================================================

def estimate_four_att(data, covariates=None):
    from sklearn.linear_model import LinearRegression
    from sklearn.neighbors import NearestNeighbors

    if covariates is None:
        covariates = COVARIATES

    clean = _fit_ps_and_trim(data, covariates)

    treated = clean[clean["treat"] == 1].copy()
    control = clean[clean["treat"] == 0].copy()

    if len(treated) == 0 or len(control) == 0:
        raise ValueError("Both treatment groups must be present.")

    X_t = treated[covariates]
    X_c = control[covariates]

    y_t = treated["re78"]
    y_c = control["re78"]

    # 1. G-computation
    model_t = LinearRegression().fit(X_t, y_t)
    model_c = LinearRegression().fit(X_c, y_c)

    predicted_t = model_t.predict(X_t)
    predicted_c = model_c.predict(X_t)

    gcomp_att = np.mean(predicted_t - predicted_c)

    # 2. IPW for ATT
    ps_c = control["ps"].clip(0.001, 0.999).to_numpy()
    control_weights = ps_c / (1 - ps_c)

    ipw_att = (
        y_t.mean()
        - np.average(y_c, weights=control_weights)
    )

    # 3. Nearest-neighbour propensity-score matching
    neighbours = NearestNeighbors(n_neighbors=1)
    neighbours.fit(control[["ps"]])

    matched_indices = neighbours.kneighbors(
        treated[["ps"]], return_distance=False
    ).ravel()

    matched_control_outcomes = y_c.iloc[
        matched_indices
    ].to_numpy()

    matching_att = np.mean(
        y_t.to_numpy() - matched_control_outcomes
    )

    
    # 4. AIPW for ATT
    m0_treated = model_c.predict(X_t)
    m0_control = model_c.predict(X_c)

    treated_residual = y_t.to_numpy() - m0_treated
    control_residual = y_c.to_numpy() - m0_control

    aipw_att = (
        np.mean(treated_residual)
        - np.sum(control_weights * control_residual)
        / len(treated)
    )


    return {
        "G-computation": gcomp_att,
        "IPW": ipw_att,
        "Matching": matching_att,
        "AIPW": aipw_att,
        "n_treated": len(treated),
        "n_control": len(control)
    }


# ============================================================
# STEP 8 - BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

def bootstrap_att(data, n_bootstrap=300, random_state=42):
    rng = np.random.default_rng(random_state)

    treated = data[data["treat"] == 1]
    control = data[data["treat"] == 0]

    point_estimates = estimate_four_att(data)

    names = [
        "G-computation",
        "IPW",
        "Matching",
        "AIPW"
    ]

    bootstrap_results = {name: [] for name in names}

    for _ in range(n_bootstrap):
        boot_t = treated.iloc[
            rng.integers(0, len(treated), size=len(treated))
        ]

        boot_c = control.iloc[
            rng.integers(0, len(control), size=len(control))
        ]

        boot_sample = pd.concat(
            [boot_t, boot_c],
            ignore_index=True
        )

        try:
            # Re-estimate propensity scores and common support
            # inside every bootstrap sample.
            estimates = estimate_four_att(boot_sample)

            for name in names:
                bootstrap_results[name].append(estimates[name])

        except (ValueError, FloatingPointError):
            continue

    summary = {}

    for name in names:
        values = np.asarray(bootstrap_results[name])

        if len(values) < 0.8 * n_bootstrap:
            raise RuntimeError(
                f"Too few successful bootstrap samples for {name}: "
                f"{len(values)}/{n_bootstrap}"
            )

        summary[name] = {
            "att": point_estimates[name],
            "ci_lower": np.percentile(values, 2.5),
            "ci_upper": np.percentile(values, 97.5),
            "bootstrap_se": np.std(values, ddof=1),
            "successful_bootstraps": len(values)
        }

    return summary, point_estimates


# ============================================================
# PART B: HILLSTROM UPLIFT MODELING
# ============================================================

def sample_ratio_mismatch(
    data,
    group_column="segment",
    expected_proportions=None
):
    """
    Check whether experiment groups follow their expected allocation.

    Returns group counts, chi-square statistic, and p-value.
    """
    counts = data[group_column].value_counts().sort_index()

    if expected_proportions is None:
        expected_proportions = {
            group: 1 / len(counts) for group in counts.index
        }

    expected = np.array([
        len(data) * expected_proportions[group]
        for group in counts.index
    ])

    chi2, p_value = stats.chisquare(
        f_obs=counts.to_numpy(),
        f_exp=expected
    )

    return {
        "counts": counts,
        "chi2": chi2,
        "p_value": p_value
    }


def welch_comparison(
    data,
    outcome,
    treatment_group,
    control_group,
    group_column="segment"
):
    """
    Compare two experiment groups using Welch's t-test.

    Returns the difference in means, standard error,
    confidence interval, and p-value.
    """
    treated = data.loc[
        data[group_column] == treatment_group, outcome
    ].dropna()

    control = data.loc[
        data[group_column] == control_group, outcome
    ].dropna()

    effect = treated.mean() - control.mean()

    se = np.sqrt(
        treated.var(ddof=1) / len(treated)
        + control.var(ddof=1) / len(control)
    )

    test = stats.ttest_ind(
        treated,
        control,
        equal_var=False
    )

    df = (
        treated.var(ddof=1) / len(treated)
        + control.var(ddof=1) / len(control)
    ) ** 2 / (
        (treated.var(ddof=1) / len(treated)) ** 2
        / (len(treated) - 1)
        + (control.var(ddof=1) / len(control)) ** 2
        / (len(control) - 1)
    )

    critical_value = stats.t.ppf(0.975, df)

    return {
        "treatment_group": treatment_group,
        "control_group": control_group,
        "treatment_mean": treated.mean(),
        "control_mean": control.mean(),
        "effect": effect,
        "se": se,
        "ci_lower": effect - critical_value * se,
        "ci_upper": effect + critical_value * se,
        "p_value": test.pvalue
    }


def cuped_adjust(
    data,
    outcome,
    covariate="history"
):
    """
    Apply CUPED variance reduction using a pre-experiment covariate.

    Returns the adjusted outcome and estimated theta.
    """
    y = data[outcome].astype(float)
    x = data[covariate].astype(float)

    theta = y.cov(x) / x.var()

    adjusted = y - theta * (x - x.mean())

    return adjusted, theta


def estimate_uplift_learners(
    data,
    treatment_group="Womens E-Mail",
    control_group="No E-Mail",
    outcome="visit",
    test_size=0.30,
    random_state=42
):
    """
    Train four uplift learners:
    S-learner, T-learner, X-learner, and DR-learner.

    Returns predictions on the held-out test set.
    """

    # 1. Keep only the two experiment groups
    df = data[
        data["segment"].isin([treatment_group, control_group])
    ].copy()

    df["treatment"] = (
        df["segment"] == treatment_group
    ).astype(int)

    # 2. Use only pre-treatment features
    numeric_features = [
        "recency", "history", "mens", "womens", "newbie"
    ]

    categorical_features = [
        "history_segment", "zip_code", "channel"
    ]

    feature_columns = numeric_features + categorical_features

    X = df[feature_columns]
    w = df["treatment"]
    y = df[outcome]

    # 3. Split into training and test sets
    X_train, X_test, w_train, w_test, y_train, y_test = (
        train_test_split(
            X,
            w,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=w
        )
    )

    # 4. Model factory
    
    def make_uplift_model(include_treatment=False):
        numeric_columns = numeric_features.copy()

        if include_treatment:
            numeric_columns.append("treatment")

        preprocessing = ColumnTransformer(
            transformers=[
                ("num", "passthrough", numeric_columns),
                (
                    "cat",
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
                random_state=random_state
            )
        )

    # 5. S-learner: one model with treatment as a feature
    X_train_s = X_train.copy()
    X_train_s["treatment"] = w_train

    model_s = make_uplift_model(include_treatment=True)
    model_s.fit(X_train_s, y_train)

    X_test_treated = X_test.copy()
    X_test_treated["treatment"] = 1

    X_test_control = X_test.copy()
    X_test_control["treatment"] = 0

    tau_s = (
        model_s.predict(X_test_treated)
        - model_s.predict(X_test_control)
    )

    # 6. T-learner: separate models for each group
    treated_mask = w_train == 1
    control_mask = w_train == 0

    model_treated = make_uplift_model()
    model_control = make_uplift_model()

    model_treated.fit(
        X_train.loc[treated_mask],
        y_train.loc[treated_mask]
    )

    model_control.fit(
        X_train.loc[control_mask],
        y_train.loc[control_mask]
    )

    mu1_test = model_treated.predict(X_test)
    mu0_test = model_control.predict(X_test)

    tau_t = mu1_test - mu0_test

    # 7. X-learner: estimate individual treatment effects
    X_treated = X_train.loc[treated_mask]
    X_control = X_train.loc[control_mask]

    y_treated = y_train.loc[treated_mask]
    y_control = y_train.loc[control_mask]

    effect_treated = (
        y_treated - model_control.predict(X_treated)
    )

    effect_control = (
        model_treated.predict(X_control) - y_control
    )

    model_effect_treated = make_uplift_model()
    model_effect_control = make_uplift_model()

    model_effect_treated.fit(
        X_treated, effect_treated
    )

    model_effect_control.fit(
        X_control, effect_control
    )

    propensity = w_train.mean()

    tau_x = (
        propensity * model_effect_control.predict(X_test)
        + (1 - propensity)
        * model_effect_treated.predict(X_test)
    )

    # 8. DR-learner: cross-fitted doubly robust scores
    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state
    )

    mu1_oof = np.zeros(len(X_train))
    mu0_oof = np.zeros(len(X_train))

    X_train_reset = X_train.reset_index(drop=True)
    w_array = w_train.to_numpy()
    y_array = y_train.to_numpy()

    for train_idx, valid_idx in kfold.split(X_train_reset):

        fold_train_X = X_train_reset.iloc[train_idx]
        fold_valid_X = X_train_reset.iloc[valid_idx]

        fold_train_w = w_array[train_idx]
        fold_train_y = y_array[train_idx]

        fold_treated = fold_train_w == 1
        fold_control = fold_train_w == 0

        fold_model1 = make_uplift_model()
        fold_model0 = make_uplift_model()

        fold_model1.fit(
            fold_train_X.iloc[np.where(fold_treated)[0]],
            fold_train_y[fold_treated]
        )

        fold_model0.fit(
            fold_train_X.iloc[np.where(fold_control)[0]],
            fold_train_y[fold_control]
        )

        mu1_oof[valid_idx] = fold_model1.predict(fold_valid_X)
        mu0_oof[valid_idx] = fold_model0.predict(fold_valid_X)

    dr_score = (
        mu1_oof - mu0_oof
        + w_array * (y_array - mu1_oof) / propensity
        - (1 - w_array) * (y_array - mu0_oof) / (1 - propensity)
    )

    model_dr = make_uplift_model()
    model_dr.fit(X_train, dr_score)

    tau_dr = model_dr.predict(X_test)

    # 9. Return predictions on the test set
    predictions = pd.DataFrame({
        "actual_visit": y_test.to_numpy(),
        "treatment": w_test.to_numpy(),
        "S-learner": tau_s,
        "T-learner": tau_t,
        "X-learner": tau_x,
        "DR-learner": tau_dr
    })

    return predictions


def calculate_qini(
    predictions,
    model,
    treatment_column="treatment",
    outcome_column="actual_visit",
    propensity=0.5
):
    """
    Calculate the Qini curve and Qini area for one uplift model.

    Predictions must come from the held-out test set.
    """
    df = predictions[
        [model, treatment_column, outcome_column]
    ].copy()

    df = df.sort_values(model, ascending=False).reset_index(drop=True)

    w = df[treatment_column].to_numpy()
    y = df[outcome_column].to_numpy()


    if propensity <= 0 or propensity >= 1:
        raise ValueError("Both treatment groups must be present.")

    contribution = (
        w * y / propensity
        - (1 - w) * y / (1 - propensity)
    )

    cumulative_gain = np.cumsum(contribution)

    x = np.arange(1, len(df) + 1) / len(df)
    random_gain = x * cumulative_gain[-1]

    qini_area = np.trapezoid(
        cumulative_gain - random_gain,
        x
    )

    curve = pd.DataFrame({
        "fraction_targeted": x,
        "cumulative_gain": cumulative_gain,
        "random_gain": random_gain
    })

    return {
        "qini_area": qini_area,
        "total_gain": cumulative_gain[-1],
        "curve": curve
    }


def evaluate_qini(
    predictions,
    models=None
):
    """
    Compare Qini scores for multiple uplift models.
    """
    if models is None:
        models = [
            "S-learner",
            "T-learner",
            "X-learner",
            "DR-learner"
        ]

    results = []

    for model in models:
        result = calculate_qini(predictions, model)

        results.append({
            "model": model,
            "qini_area": result["qini_area"],
            "total_gain": result["total_gain"]
        })

    return pd.DataFrame(results)



def uplift_decile_calibration(
    predictions,
    model,
    n_bins=10
):
    """
    Compare predicted uplift with observed treatment effects
    across deciles, from highest to lowest predicted uplift.
    """
    df = predictions[
        [model, "treatment", "actual_visit"]
    ].copy()

    df["rank"] = df[model].rank(
        ascending=False,
        method="first"
    )

    df["decile"] = pd.qcut(
        df["rank"],
        n_bins,
        labels=False
    ) + 1

    results = []

    for decile, group in df.groupby("decile"):
        treated = group[group["treatment"] == 1]
        control = group[group["treatment"] == 0]

        observed_uplift = (
            treated["actual_visit"].mean()
            - control["actual_visit"].mean()
        )

        results.append({
            "model": model,
            "decile": decile,
            "predicted_uplift": group[model].mean(),
            "observed_uplift": observed_uplift,
            "customers": len(group)
        })

    return pd.DataFrame(results)


def evaluate_email_policy(
    predictions,
    models=None,
    treatment_cost=0.02,
    visit_value=0.60,
    propensity=0.5
):
    """
    Evaluate targeting policies using inverse probability weighting.

    The decision rule targets customers whose predicted uplift
    is greater than treatment_cost / visit_value.
    """
    if models is None:
        models = [
            "S-learner",
            "T-learner",
            "X-learner",
            "DR-learner"
        ]

    if propensity <= 0 or propensity >= 1:
        raise ValueError("Propensity must be between 0 and 1.")

    w = predictions["treatment"].to_numpy()
    y = predictions["actual_visit"].to_numpy()

    threshold = treatment_cost / visit_value

    policies = {
        "Send none": np.zeros(len(predictions)),
        "Send all": np.ones(len(predictions))
    }

    for model in models:
        policies[model] = (
            predictions[model].to_numpy() > threshold
        ).astype(float)

    results = []

    for name, send in policies.items():
        estimated_visits = np.mean(
            w * y * send / propensity
            + (1 - w) * y * (1 - send) / (1 - propensity)
        )

        proportion_sent = np.mean(send)

        net_value = (
            visit_value * estimated_visits
            - treatment_cost * proportion_sent
        )

        results.append({
            "policy": name,
            "proportion_sent": proportion_sent,
            "estimated_visits": estimated_visits,
            "estimated_net_value": net_value
        })

    return pd.DataFrame(results)
