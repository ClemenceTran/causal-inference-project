
import numpy as np
import pandas as pd
import pytest

import causal_project as cp


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def small_nsw():
    """Small synthetic dataset for Part A tests."""
    rng = np.random.default_rng(42)
    n = 120

    age = rng.integers(18, 55, n)
    educ = rng.integers(8, 18, n)
    treat = np.array([0, 1] * (n // 2))
    rng.shuffle(treat)

    re74 = rng.normal(10000, 3000, n)
    re75 = rng.normal(12000, 3000, n)

    re78 = (
        1500 * treat
        + 200 * age
        + 100 * educ
        + 0.3 * re74
        + rng.normal(0, 1000, n)
    )

    return pd.DataFrame({
        "treat": treat,
        "age": age,
        "educ": educ,
        "re74": re74,
        "re75": re75,
        "re78": re78
    })


@pytest.fixture
def hillstrom_small():
    """Synthetic Hillstrom-style dataset for Part B tests."""
    rng = np.random.default_rng(42)
    n = 240

    treatment = np.array([0, 1] * (n // 2))
    rng.shuffle(treatment)

    recency = rng.integers(1, 13, n)
    history = rng.uniform(0, 500, n)
    mens = rng.integers(0, 2, n)
    womens = rng.integers(0, 2, n)
    newbie = rng.integers(0, 2, n)

    probability = (
        0.08
        + 0.025 * treatment
        + 0.00005 * history
        + 0.015 * womens
    )
    probability = np.clip(probability, 0.01, 0.8)

    visit = rng.binomial(1, probability)

    return pd.DataFrame({
        "segment": np.where(
            treatment == 1,
            "Womens E-Mail",
            "No E-Mail"
        ),
        "recency": recency,
        "history": history,
        "mens": mens,
        "womens": womens,
        "newbie": newbie,
        "history_segment": rng.choice(
            ["Low", "Medium", "High"], n
        ),
        "zip_code": rng.choice(
            ["Urban", "Suburban", "Rural"], n
        ),
        "channel": rng.choice(
            ["Web", "Phone", "Multichannel"], n
        ),
        "visit": visit
    })


# ============================================================
# PART A: EXPERIMENTAL ANALYSIS
# ============================================================

def test_experimental_att(small_nsw):
    result = cp.experimental_att(small_nsw)

    assert result["n_treated"] == 60
    assert result["n_control"] == 60
    assert result["att"] > 0
    assert result["ci_lower"] < result["att"]
    assert result["ci_upper"] > result["att"]


def test_regression_adjusted_att(small_nsw):
    result = cp.regression_adjusted_att(
        small_nsw,
        covariates=["age", "educ", "re74", "re75"]
    )

    assert result["att"] > 0
    assert result["se"] > 0
    assert result["ci_lower"] < result["ci_upper"]


def test_standardized_mean_difference(small_nsw):
    result = cp.standardized_mean_difference(
        small_nsw,
        covariates=["age", "educ"]
    )

    assert list(result.index) == ["age", "educ"]
    assert np.isfinite(result.to_numpy()).all()


def test_naive_cps_comparison(small_nsw):
    cps = small_nsw[small_nsw["treat"] == 0].copy()

    result = cp.naive_cps_comparison(
        small_nsw, cps
    )

    assert result["n_treated"] == 60
    assert result["n_controls"] == 60
    assert np.isfinite(result["naive_att"])


def test_propensity_scores(small_nsw):
    result, logistic, boosting = cp.estimate_propensity_scores(
        small_nsw,
        covariates=["age", "educ", "re74", "re75"]
    )

    assert "ps_logit" in result.columns
    assert "ps_gb" in result.columns
    assert result["ps_logit"].between(0, 1).all()
    assert result["ps_gb"].between(0, 1).all()


def test_common_support_and_att_weights(small_nsw):
    scored, _, _ = cp.estimate_propensity_scores(
        small_nsw,
        covariates=["age", "educ", "re74", "re75"]
    )

    trimmed, lower, upper = cp.trim_to_common_support(
        scored, "ps_logit"
    )

    assert lower <= upper
    assert trimmed["ps_logit"].between(lower, upper).all()

    result = cp.calculate_att_weights(
        trimmed, "ps_logit"
    )

    assert result["att_weight"].min() > 0 if "att_weight" in result else (
        result["data"]["att_weight"].min() > 0
    )
    assert np.isfinite(result["att"])
    assert result["effective_control_n"] > 0


def test_four_att_estimators(small_nsw):
    result = cp.estimate_four_att(
        small_nsw,
        covariates=["age", "educ", "re74", "re75"]
    )

    for name in ["G-computation", "IPW", "Matching", "AIPW"]:
        assert np.isfinite(result[name])

    assert result["n_treated"] > 0
    assert result["n_control"] > 0


def test_bootstrap_att_runs(monkeypatch, small_nsw):
    """Test bootstrap orchestration without repeated model fitting."""

    estimates = {
        "G-computation": 100.0,
        "IPW": 110.0,
        "Matching": 105.0,
        "AIPW": 108.0
    }

    def fake_estimator(data):
        return estimates.copy()

    monkeypatch.setattr(
        cp, "estimate_four_att", fake_estimator
    )

    summary, point_estimates = cp.bootstrap_att(
        small_nsw,
        n_bootstrap=10,
        random_state=42
    )

    assert set(summary) == set(estimates)
    assert point_estimates == estimates

    for result in summary.values():
        assert result["successful_bootstraps"] == 10
        assert result["ci_lower"] <= result["ci_upper"]


# ============================================================
# PART B: EXPERIMENTAL ANALYSIS
# ============================================================

def test_sample_ratio_mismatch(hillstrom_small):
    result = cp.sample_ratio_mismatch(hillstrom_small)

    assert result["counts"].sum() == len(hillstrom_small)
    assert 0 <= result["p_value"] <= 1
    assert result["chi2"] >= 0


def test_welch_comparison(hillstrom_small):
    result = cp.welch_comparison(
        hillstrom_small,
        outcome="visit",
        treatment_group="Womens E-Mail",
        control_group="No E-Mail"
    )

    assert result["se"] > 0
    assert result["ci_lower"] < result["ci_upper"]
    assert 0 <= result["p_value"] <= 1


def test_cuped_adjustment(hillstrom_small):
    adjusted, theta = cp.cuped_adjust(
        hillstrom_small,
        outcome="visit",
        covariate="history"
    )

    assert len(adjusted) == len(hillstrom_small)
    assert np.isfinite(adjusted).all()
    assert np.isfinite(theta)


# ============================================================
# PART B: UPLIFT MODELING
# ============================================================

def test_four_uplift_learners(hillstrom_small):
    predictions = cp.estimate_uplift_learners(
        hillstrom_small
    )

    expected_columns = [
        "actual_visit",
        "treatment",
        "S-learner",
        "T-learner",
        "X-learner",
        "DR-learner"
    ]

    assert list(predictions.columns) == expected_columns
    assert len(predictions) > 0
    assert predictions.isna().sum().sum() == 0

    model_columns = expected_columns[2:]

    assert np.isfinite(
        predictions[model_columns].to_numpy()
    ).all()


def test_qini_evaluation(hillstrom_small):
    predictions = cp.estimate_uplift_learners(
        hillstrom_small
    )

    result = cp.evaluate_qini(predictions)

    assert len(result) == 4
    assert set(result["model"]) == {
        "S-learner",
        "T-learner",
        "X-learner",
        "DR-learner"
    }

    assert np.isfinite(result["qini_area"]).all()


def test_uplift_calibration(hillstrom_small):
    predictions = cp.estimate_uplift_learners(
        hillstrom_small
    )

    result = cp.uplift_decile_calibration(
        predictions,
        "S-learner"
    )

    assert len(result) == 10
    assert result["decile"].tolist() == list(range(1, 11))
    assert result["customers"].sum() == len(predictions)


def test_email_policy(hillstrom_small):
    predictions = cp.estimate_uplift_learners(
        hillstrom_small
    )

    result = cp.evaluate_email_policy(predictions)

    assert len(result) == 6
    assert result["proportion_sent"].between(0, 1).all()
    assert np.isfinite(
        result["estimated_net_value"]
    ).all()

    assert "Send none" in result["policy"].values
    assert "Send all" in result["policy"].values
