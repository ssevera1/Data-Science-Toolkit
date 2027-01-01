"""Input validation for statistical tests."""

import logging
import pandas as pd
import numpy as np
from core.state import get_df, get_var_type

logger = logging.getLogger(__name__)


def _check_df_not_empty(df):
    """Return a failure tuple if df is empty or all-NaN, else None."""
    if df.empty or df.isna().all().all():
        logger.debug("Validation failed: DataFrame is empty or all values are NaN")
        return False, "DataFrame is empty or contains only NaN values."
    return None


def validate_column_exists(col_name):
    """Check if column exists in the DataFrame."""
    df = get_df()

    empty_check = _check_df_not_empty(df)
    if empty_check:
        return empty_check

    if col_name not in df.columns:
        logger.debug(f"Column validation failed: '{col_name}' not found in columns {list(df.columns)}")
        return False, f"Column '{col_name}' not found."
    logger.debug(f"Column validation passed: '{col_name}' exists")
    return True, None


def validate_metric(col_name):
    """Validate that a column has numeric data."""
    df = get_df()
    empty_check = _check_df_not_empty(df)
    if empty_check:
        return empty_check
    series = pd.to_numeric(df[col_name], errors="coerce").dropna()
    logger.debug(f"Metric validation for '{col_name}': {len(series)} numeric values after coercion")
    if len(series) < 2:
        logger.debug(f"Metric validation failed: '{col_name}' has {len(series)} numeric values (minimum 2 required)")
        return False, f"'{col_name}' needs at least 2 numeric values."
    logger.debug(f"Metric validation passed: '{col_name}' has {len(series)} valid numeric values")
    return True, None


def validate_groups(metric_col, group_col, min_groups=2, max_groups=None, min_group_size=2):
    """Validate grouping variable has the right number of groups with sufficient data."""
    df = get_df()
    empty_check = _check_df_not_empty(df)
    if empty_check:
        return empty_check
    clean = df[[metric_col, group_col]].dropna()
    clean[metric_col] = pd.to_numeric(clean[metric_col], errors="coerce")
    clean = clean.dropna()

    logger.debug(f"Groups validation for metric='{metric_col}', group_col='{group_col}': {len(clean)} rows after coercion")

    if len(clean) < 2:
        logger.debug(f"Groups validation failed: insufficient data, {len(clean)} rows after numeric coercion (minimum 2 required)")
        return False, f"Insufficient data after numeric coercion in '{metric_col}' and '{group_col}'."

    groups = clean[group_col].unique()
    n_groups = len(groups)

    logger.debug(f"Groups validation: found {n_groups} groups: {list(groups)}")

    if n_groups < min_groups:
        logger.debug(f"Groups validation failed: {n_groups} groups found, minimum {min_groups} required")
        return False, f"'{group_col}' needs at least {min_groups} groups, found {n_groups}."

    if max_groups and n_groups > max_groups:
        logger.debug(f"Groups validation failed: {n_groups} groups found, maximum {max_groups} allowed")
        return False, f"'{group_col}' has {n_groups} groups, maximum is {max_groups}."

    # Check each group has enough data
    for g in groups:
        n = len(clean[clean[group_col] == g])
        logger.debug(f"Group '{g}' has {n} observations")
        if n < min_group_size:
            logger.debug(f"Groups validation failed: group '{g}' has {n} observations (minimum {min_group_size} required)")
            return False, f"Group '{g}' in '{group_col}' has fewer than {min_group_size} observations."

    logger.debug(f"Groups validation passed: {n_groups} groups with sufficient observations")
    return True, None


def validate_two_metrics(col1, col2):
    """Validate two metric columns have paired data."""
    df = get_df()
    empty_check = _check_df_not_empty(df)
    if empty_check:
        return empty_check
    clean = df[[col1, col2]].copy()
    clean[col1] = pd.to_numeric(clean[col1], errors="coerce")
    clean[col2] = pd.to_numeric(clean[col2], errors="coerce")
    clean = clean.dropna()

    logger.debug(f"Two metrics validation for '{col1}' and '{col2}': {len(clean)} paired observations after coercion")
    if len(clean) < 3:
        logger.debug(f"Two metrics validation failed: {len(clean)} paired observations (minimum 3 required)")
        return False, f"Need at least 3 paired observations, found {len(clean)}."
    logger.debug(f"Two metrics validation passed: {len(clean)} paired observations")
    return True, None


def validate_binary(col_name):
    """Validate that a column has exactly 2 unique non-null values."""
    df = get_df()
    values = df[col_name].dropna().unique()
    logger.debug(f"Binary validation for '{col_name}': found {len(values)} unique values {list(values)}")
    if len(values) != 2:
        logger.debug(f"Binary validation failed: {len(values)} unique values found (exactly 2 required)")
        return False, f"'{col_name}' must have exactly 2 categories, found {len(values)}."
    logger.debug(f"Binary validation passed: '{col_name}' has exactly 2 categories")
    return True, None


def validate_nominal(col_name, min_categories=2):
    """Validate a nominal variable."""
    df = get_df()
    values = df[col_name].dropna().unique()
    logger.debug(f"Nominal validation for '{col_name}': found {len(values)} categories (minimum {min_categories} required)")
    if len(values) < min_categories:
        logger.debug(f"Nominal validation failed: {len(values)} categories found, minimum {min_categories} required")
        return False, f"'{col_name}' needs at least {min_categories} categories, found {len(values)}."
    logger.debug(f"Nominal validation passed: '{col_name}' has {len(values)} categories")
    return True, None


def validate_categorical(col_name, min_category_size=2, min_sample_size=None):
    """Validate a categorical column, ensuring sufficient sample size and category distribution."""
    df = get_df()
    empty_check = _check_df_not_empty(df)
    if empty_check:
        return empty_check

    clean = df[col_name].dropna()
    logger.debug(f"Categorical validation for '{col_name}': {len(clean)} non-null values")

    if min_sample_size is not None and len(clean) < min_sample_size:
        logger.debug(f"Categorical validation failed: '{col_name}' has {len(clean)} observations (minimum {min_sample_size} required)")
        return False, f"'{col_name}' needs at least {min_sample_size} observations, found {len(clean)}."

    if len(clean) < 2:
        logger.debug(f"Categorical validation failed: '{col_name}' has {len(clean)} non-null values (minimum 2 required)")
        return False, f"'{col_name}' needs at least 2 valid values."

    value_counts = clean.value_counts()
    value_counts = value_counts[value_counts > 0]
    n_categories = len(value_counts)
    logger.debug(f"Categorical validation: '{col_name}' has {n_categories} unique categories")

    undersized = value_counts[value_counts < min_category_size]
    if len(undersized) > 0:
        category_word = "category" if len(undersized) == 1 else "categories"
        logger.debug(f"Categorical validation failed: '{col_name}' has {len(undersized)} {category_word} with fewer than {min_category_size} observations: {list(undersized.index)}")
        return False, f"'{col_name}' has {len(undersized)} {category_word} with fewer than {min_category_size} observations: {list(undersized.index)}."

    logger.debug(f"Categorical validation passed: '{col_name}' has {len(clean)} valid values in {n_categories} categories")
    return True, None


def validate_categorical_by_group(col_name, group_col, min_category_size=2, min_sample_size=None):
    """Validate categorical column has minimum sample size per category within each group."""
    df = get_df()
    empty_check = _check_df_not_empty(df)
    if empty_check:
        return empty_check

    clean = df[[col_name, group_col]].dropna()
    logger.debug(f"Categorical by group validation for '{col_name}' grouped by '{group_col}': {len(clean)} rows after dropna")

    if min_sample_size is not None and len(clean) < min_sample_size:
        logger.debug(f"Categorical by group validation failed: {len(clean)} rows (minimum {min_sample_size} required)")
        return False, f"'{col_name}' and '{group_col}' need at least {min_sample_size} observations total, found {len(clean)}."

    if len(clean) < 2:
        logger.debug(f"Categorical by group validation failed: {len(clean)} rows (minimum 2 required)")
        return False, f"Insufficient data in '{col_name}' and '{group_col}'."

    cell_counts = clean.groupby(group_col)[col_name].value_counts()
    logger.debug(f"Categorical by group validation: cell counts {cell_counts.to_dict()}")

    undersized = cell_counts[cell_counts < min_category_size]
    if len(undersized) > 0:
        cell_word = "cell" if len(undersized) == 1 else "cells"
        group, category = undersized.index[0]
        logger.debug(f"Categorical by group validation failed: {len(undersized)} group/category {cell_word} with fewer than {min_category_size} observations")
        return False, (
            f"'{col_name}' has {len(undersized)} group/category {cell_word} with fewer than "
            f"{min_category_size} observations, e.g. group '{group}' category '{category}'."
        )

    logger.debug(f"Categorical by group validation passed: '{col_name}' grouped by '{group_col}' has sufficient observations in every cell")
    return True, None


def validate_chi_squared(col1, col2, min_expected_frequency=5, min_category_size=0):
    """Validate two categorical columns for chi-squared test assumptions."""
    df = get_df()
    empty_check = _check_df_not_empty(df)
    if empty_check:
        return empty_check

    clean = df[[col1, col2]].dropna()
    logger.debug(f"Chi-squared validation for '{col1}' and '{col2}': {len(clean)} rows after dropna")

    if len(clean) < 2:
        logger.debug(f"Chi-squared validation failed: {len(clean)} rows (minimum 2 required)")
        return False, f"Insufficient data in '{col1}' and '{col2}'."

    contingency_table = pd.crosstab(clean[col1], clean[col2])
    logger.debug(f"Chi-squared validation: contingency table shape {contingency_table.shape}")

    if contingency_table.shape[0] < 2 or contingency_table.shape[1] < 2:
        logger.debug(f"Chi-squared validation failed: contingency table has insufficient dimensions {contingency_table.shape}")
        return False, f"'{col1}' and '{col2}' each need at least 2 categories."

    # Check minimum category size per cell (opt-in; disabled when min_category_size=0)
    cell_counts = contingency_table.stack()
    undersized = cell_counts[cell_counts < min_category_size]
    if len(undersized) > 0:
        cell_word = "cell" if len(undersized) == 1 else "cells"
        row, col = undersized.index[0]
        logger.debug(f"Chi-squared validation failed: {len(undersized)} {cell_word} have fewer than {min_category_size} observations")
        return False, (
            f"Chi-squared test requires at least {min_category_size} observation(s) per cell (configured minimum). "
            f"{len(undersized)} {cell_word} fall below this threshold, e.g. '{col1}'='{row}' '{col2}'='{col}'. Consider collapsing categories."
        )

    total = contingency_table.sum().sum()
    row_totals = contingency_table.sum(axis=1).to_numpy()
    col_totals = contingency_table.sum(axis=0).to_numpy()
    expected = np.outer(row_totals, col_totals) / total
    n_low_expected = (expected < min_expected_frequency).sum()

    if n_low_expected > 0:
        pct_low = 100 * n_low_expected / expected.size
        logger.debug(f"Chi-squared validation failed: {n_low_expected} cells ({pct_low:.1f}%) have expected frequency < {min_expected_frequency}")
        return False, (
            f"Chi-squared test requires expected frequency ≥ {min_expected_frequency} in each cell. "
            f"{n_low_expected} cells ({pct_low:.1f}%) fall below this threshold. Consider collapsing categories."
        )

    logger.debug(f"Chi-squared validation passed: all cells have expected frequency ≥ {min_expected_frequency}")
    return True, None


def validate_survival_inputs(time_col, event_col):
    """Validate survival analysis time and event columns."""
    df = get_df()
    empty_check = _check_df_not_empty(df)
    if empty_check:
        return empty_check

    # Time: numeric and non-negative
    time_vals = pd.to_numeric(df[time_col], errors="coerce").dropna()
    logger.debug(f"Survival validation for time_col='{time_col}': {len(time_vals)} numeric time values")
    if len(time_vals) < 2:
        logger.debug(f"Survival validation failed: '{time_col}' has {len(time_vals)} numeric values (minimum 2 required)")
        return False, f"'{time_col}' needs at least 2 numeric values."
    if (time_vals < 0).any():
        logger.debug(f"Survival validation failed: '{time_col}' contains negative values")
        return False, f"'{time_col}' contains negative values. Time must be non-negative."

    # Event: binary 0/1 only
    event_vals = pd.to_numeric(df[event_col], errors="coerce").dropna()
    unique_events = set(event_vals.unique())
    logger.debug(f"Survival validation for event_col='{event_col}': {len(event_vals)} event values, unique: {unique_events}")
    if not unique_events.issubset({0, 1, 0.0, 1.0}):
        logger.debug(f"Survival validation failed: '{event_col}' contains non-binary values {unique_events}")
        return False, f"'{event_col}' must contain only 0 (censored) and 1 (event) values."
    if 1 not in unique_events and 1.0 not in unique_events:
        logger.debug(f"Survival validation failed: '{event_col}' has no events (no 1 values)")
        return False, f"'{event_col}' has no events (no 1 values). Need at least one event."

    # Check at least 2 complete pairs
    clean = df[[time_col, event_col]].copy()
    clean[time_col] = pd.to_numeric(clean[time_col], errors="coerce")
    clean[event_col] = pd.to_numeric(clean[event_col], errors="coerce")
    clean = clean.dropna()
    logger.debug(f"Survival validation: {len(clean)} complete time-event pairs after coercion")
    if len(clean) < 2:
        logger.debug(f"Survival validation failed: {len(clean)} complete pairs (minimum 2 required)")
        return False, "Need at least 2 complete time-event pairs."

    logger.debug(f"Survival validation passed: time_col='{time_col}', event_col='{event_col}'")
    return True, None


def get_clean_data(columns):
    """Get a DataFrame with only the specified columns, dropping all-NA rows."""
    df = get_df()
    subset = df[columns].copy()
    return subset.dropna()


def coerce_numeric(df, columns):
    """Coerce specified columns to numeric."""
    for c in columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    result = df.dropna(subset=columns)
    logger.debug(f"Coerce numeric for columns {columns}: {len(result)} rows after coercion")
    if len(result) < 2:
        logger.debug(f"Coerce numeric failed: {len(result)} rows remain (minimum 2 required)")
        raise ValueError(f"Insufficient data after numeric coercion: {len(result)} rows remain (minimum 2 required).")
    return result
