import pandas as pd
import pytest
from metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


# --- Shared fixtures ---

@pytest.fixture
def simple_df():
    return pd.DataFrame({
        "employee_id": [1, 2, 3, 4],
        "department": ["Sales", "Sales", "HR", "HR"],
        "overtime": ["Yes", "No", "Yes", "No"],
        "monthly_income": [4000, 6000, 3000, 7000],
        "job_satisfaction": [1, 3, 1, 4],
        "attrition": ["Yes", "No", "Yes", "No"],
    })


# --- attrition_rate ---

def test_attrition_rate_returns_expected_percent(simple_df):
    assert attrition_rate(simple_df) == 50.0


def test_attrition_rate_zero_when_no_leavers():
    df = pd.DataFrame({
        "employee_id": [1, 2],
        "attrition": ["No", "No"],
    })
    assert attrition_rate(df) == 0.0


def test_attrition_rate_hundred_when_all_leave():
    df = pd.DataFrame({
        "employee_id": [1, 2],
        "attrition": ["Yes", "Yes"],
    })
    assert attrition_rate(df) == 100.0


# --- attrition_by_department ---

def test_attrition_by_department_returns_expected_columns(simple_df):
    result = attrition_by_department(simple_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_calculates_correct_rates(simple_df):
    result = attrition_by_department(simple_df)
    sales = result[result["department"] == "Sales"].iloc[0]
    hr = result[result["department"] == "HR"].iloc[0]

    assert sales["employees"] == 2
    assert sales["leavers"] == 1
    assert sales["attrition_rate"] == 50.0

    assert hr["employees"] == 2
    assert hr["leavers"] == 1
    assert hr["attrition_rate"] == 50.0


def test_attrition_by_department_sorted_descending():
    df = pd.DataFrame({
        "employee_id": [1, 2, 3, 4, 5],
        "department": ["Sales", "Sales", "HR", "HR", "HR"],
        "attrition": ["Yes", "Yes", "Yes", "No", "No"],
    })
    result = attrition_by_department(df)
    rates = list(result["attrition_rate"])
    assert rates == sorted(rates, reverse=True)


# --- attrition_by_overtime ---

def test_attrition_by_overtime_returns_expected_columns(simple_df):
    result = attrition_by_overtime(simple_df)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


def test_attrition_by_overtime_calculates_correct_rates(simple_df):
    result = attrition_by_overtime(simple_df)
    yes_row = result[result["overtime"] == "Yes"].iloc[0]
    no_row = result[result["overtime"] == "No"].iloc[0]

    # Both overtime=Yes employees left; neither overtime=No employee left
    assert yes_row["leavers"] == 2
    assert yes_row["attrition_rate"] == 100.0
    assert no_row["leavers"] == 0
    assert no_row["attrition_rate"] == 0.0


# --- average_income_by_attrition ---

def test_average_income_by_attrition_returns_expected_columns(simple_df):
    result = average_income_by_attrition(simple_df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]


def test_average_income_by_attrition_calculates_correct_means(simple_df):
    result = average_income_by_attrition(simple_df)
    # Leavers: incomes 4000, 3000 → mean 3500
    # Stayers: incomes 6000, 7000 → mean 6500
    yes_income = result[result["attrition"] == "Yes"]["avg_monthly_income"].iloc[0]
    no_income = result[result["attrition"] == "No"]["avg_monthly_income"].iloc[0]
    assert yes_income == 3500.0
    assert no_income == 6500.0


# --- satisfaction_summary ---

def test_satisfaction_summary_returns_expected_columns(simple_df):
    result = satisfaction_summary(simple_df)
    assert list(result.columns) == ["job_satisfaction", "total_employees", "leavers", "attrition_rate"]


def test_satisfaction_summary_rates_within_each_group(simple_df):
    result = satisfaction_summary(simple_df)
    # satisfaction=1: 2 employees (IDs 1,3), both left → 100%
    # satisfaction=3: 1 employee (ID 2), did not leave → 0%
    # satisfaction=4: 1 employee (ID 4), did not leave → 0%
    sat1 = result[result["job_satisfaction"] == 1].iloc[0]
    sat3 = result[result["job_satisfaction"] == 3].iloc[0]

    assert sat1["total_employees"] == 2
    assert sat1["leavers"] == 2
    assert sat1["attrition_rate"] == 100.0

    assert sat3["total_employees"] == 1
    assert sat3["leavers"] == 0
    assert sat3["attrition_rate"] == 0.0


def test_satisfaction_summary_sorted_by_satisfaction(simple_df):
    result = satisfaction_summary(simple_df)
    scores = list(result["job_satisfaction"])
    assert scores == sorted(scores)
