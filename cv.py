"""Walk-forward folds: train on all past, test on one calendar year."""
import pandas as pd


def folds(d, first_test_year):
    """Yield (year, train_mask, test_mask). Purge: a training row must have its whole
    label window (up to exit_time) finished before the test year starts."""
    for yr in sorted(set(d.index.year)):
        if yr < first_test_year:
            continue
        start = pd.Timestamp(f"{yr}-01-01")
        yield yr, (d["exit_time"] < start).values, (d.index.year == yr)
