"""Tests for the empty/all-NaN DataFrame guard in core/validators.py."""

import pandas as pd
import pytest
import streamlit as st

from core.validators import (
    validate_categorical,
    validate_categorical_by_group,
    validate_chi_squared,
    validate_column_exists,
    validate_groups,
    validate_survival_inputs,
    validate_two_metrics,
)

EMPTY_MESSAGE = "DataFrame is empty or contains only NaN values."


@pytest.fixture(autouse=True)
def clean_state():
    st.session_state.pop("df", None)
    yield
    st.session_state.pop("df", None)


def set_df(df):
    st.session_state["df"] = df


# validate_groups, validate_two_metrics, and validate_survival_inputs are the
# validators pages/*.py actually call. Each must short-circuit on an empty or
# all-NaN DataFrame instead of falling through to a KeyError or a generic
# "insufficient data" message once a real column name is missing.


def test_validate_groups_rejects_empty_df():
    set_df(pd.DataFrame())
    assert validate_groups("metric", "group") == (False, EMPTY_MESSAGE)


def test_validate_groups_rejects_all_nan_df():
    set_df(pd.DataFrame({"metric": [None, None], "group": [None, None]}))
    assert validate_groups("metric", "group") == (False, EMPTY_MESSAGE)


def test_validate_groups_passes_through_for_populated_df():
    set_df(pd.DataFrame({"metric": [1, 2, 3, 4], "group": ["a", "a", "b", "b"]}))
    ok, msg = validate_groups("metric", "group")
    assert (ok, msg) == (True, None)


def test_validate_two_metrics_rejects_empty_df():
    set_df(pd.DataFrame())
    assert validate_two_metrics("col1", "col2") == (False, EMPTY_MESSAGE)


def test_validate_two_metrics_rejects_all_nan_df():
    set_df(pd.DataFrame({"col1": [None, None], "col2": [None, None]}))
    assert validate_two_metrics("col1", "col2") == (False, EMPTY_MESSAGE)


def test_validate_survival_inputs_rejects_empty_df():
    set_df(pd.DataFrame())
    assert validate_survival_inputs("time", "event") == (False, EMPTY_MESSAGE)


def test_validate_survival_inputs_rejects_all_nan_df():
    set_df(pd.DataFrame({"time": [None, None], "event": [None, None]}))
    assert validate_survival_inputs("time", "event") == (False, EMPTY_MESSAGE)


def test_validate_column_exists_rejects_all_nan_df():
    set_df(pd.DataFrame({"col": [None, None]}))
    assert validate_column_exists("col") == (False, EMPTY_MESSAGE)


def test_validate_categorical_accepts_string_values():
    set_df(pd.DataFrame({"col": ["red", "blue", "green", "red", "blue", "green"]}))
    assert validate_categorical("col") == (True, None)


def test_validate_categorical_rejects_too_few_values():
    set_df(pd.DataFrame({"col": ["red", None]}))
    ok, msg = validate_categorical("col")
    assert ok is False
    assert "at least 2 valid values" in msg


def test_validate_categorical_accepts_single_category_with_enough_observations():
    set_df(pd.DataFrame({"col": ["red", "red", "red"]}))
    assert validate_categorical("col") == (True, None)


def test_validate_categorical_rejects_undersized_category():
    set_df(pd.DataFrame({"col": ["red", "red", "blue"]}))
    ok, msg = validate_categorical("col", min_category_size=2)
    assert ok is False
    assert "1 category with fewer than 2 observations" in msg
    assert "blue" in msg


def test_validate_categorical_accepts_all_categories_meeting_min_size():
    set_df(pd.DataFrame({"col": ["red", "red", "blue", "blue"]}))
    assert validate_categorical("col", min_category_size=2) == (True, None)


def test_validate_categorical_rejects_below_min_sample_size():
    set_df(pd.DataFrame({"col": ["red", "red", "blue", "blue"]}))
    ok, msg = validate_categorical("col", min_sample_size=10)
    assert ok is False
    assert "at least 10 observations, found 4" in msg


def test_validate_categorical_accepts_at_min_sample_size():
    set_df(pd.DataFrame({"col": ["red", "red", "blue", "blue"]}))
    assert validate_categorical("col", min_sample_size=4) == (True, None)


def test_validate_categorical_min_sample_size_message_takes_precedence_over_floor():
    set_df(pd.DataFrame({"col": ["red"]}))
    ok, msg = validate_categorical("col", min_sample_size=30)
    assert ok is False
    assert "at least 30 observations, found 1" in msg


def test_validate_categorical_by_group_rejects_undersized_cell_despite_sufficient_global_count():
    # Group B has only one "X" observation even though X totals 6 and Y
    # totals 5 across both groups combined. A global category count would
    # miss this; the check must catch the sparse (group, category) cell.
    set_df(
        pd.DataFrame(
            {
                "cat": ["X"] * 6 + ["Y"] * 5,
                "grp": ["A"] * 5 + ["B"] + ["B"] * 5,
            }
        )
    )
    ok, msg = validate_categorical_by_group("cat", "grp", min_category_size=2)
    assert ok is False
    assert "group 'B' category 'X'" in msg


def test_validate_categorical_by_group_accepts_when_every_cell_meets_min_size():
    set_df(
        pd.DataFrame(
            {
                "cat": ["X", "X", "Y", "Y", "X", "X", "Y", "Y"],
                "grp": ["A", "A", "A", "A", "B", "B", "B", "B"],
            }
        )
    )
    assert validate_categorical_by_group("cat", "grp", min_category_size=2) == (True, None)


def test_validate_categorical_by_group_rejects_insufficient_rows():
    set_df(pd.DataFrame({"cat": ["X", None], "grp": ["A", "A"]}))
    ok, msg = validate_categorical_by_group("cat", "grp")
    assert ok is False
    assert "Insufficient data" in msg


def test_validate_chi_squared_rejects_low_expected_frequency_with_disjoint_labels():
    # col1 and col2 categories are disjoint label sets ({x,y,z} vs {p,q}).
    # A row/column-totals outer product correctly flags the sparse "z" row
    # (expected frequency 1 < 5) in both cells; an index-aligned multiply
    # (pandas aligns on the union of mismatched labels) instead produces
    # all-NaN expected frequencies, which never compare below the
    # threshold, so the bug silently reports "no issue" for every table
    # like this.
    set_df(
        pd.DataFrame(
            {
                "col1": ["x"] * 25 + ["y"] * 25 + ["z"] * 1 + ["x"] * 25 + ["y"] * 25 + ["z"] * 1,
                "col2": ["p"] * 51 + ["q"] * 51,
            }
        )
    )
    ok, msg = validate_chi_squared("col1", "col2")
    assert ok is False
    assert "expected frequency" in msg


def test_validate_chi_squared_accepts_when_all_expected_frequencies_meet_minimum():
    set_df(
        pd.DataFrame(
            {
                "col1": ["x"] * 20 + ["y"] * 20,
                "col2": (["p"] * 10 + ["q"] * 10) * 2,
            }
        )
    )
    assert validate_chi_squared("col1", "col2") == (True, None)


def test_validate_chi_squared_accepts_zero_cell_with_adequate_expected_frequencies():
    # Contingency table has an observed zero cell ("x"/"p") but every
    # expected frequency is >= 5, so the default (opt-in-disabled)
    # min_category_size must not reject it.
    set_df(
        pd.DataFrame(
            {
                "col1": ["x"] * 50 + ["y"] * 100,
                "col2": ["q"] * 50 + ["p"] * 50 + ["q"] * 50,
            }
        )
    )
    assert validate_chi_squared("col1", "col2") == (True, None)


def test_validate_chi_squared_rejects_undersized_cell_when_opted_in():
    set_df(
        pd.DataFrame(
            {
                "col1": ["x"] * 50 + ["y"] * 100,
                "col2": ["q"] * 50 + ["p"] * 50 + ["q"] * 50,
            }
        )
    )
    ok, msg = validate_chi_squared("col1", "col2", min_category_size=1)
    assert ok is False
    assert "1 cell" in msg
    assert "'x'" in msg and "'p'" in msg
