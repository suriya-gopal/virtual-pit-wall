import pandas as pd
import pytest

from vpw import config
from vpw.dataset import assign_split, load_split


def test_val_and_test_rounds_do_not_overlap():
    assert not set(config.VAL_ROUNDS_2025) & set(config.TEST_ROUNDS_2025)


def test_assign_split_keeps_races_whole():
    df = pd.DataFrame({
        "season": [2022, 2024, 2025, 2025, 2025],
        "round": [1, 5, 3, 3, 20],
    })
    split = assign_split(df)
    assert split.tolist() == ["train", "train", "val", "val", "test"]


def test_test_split_is_locked():
    with pytest.raises(PermissionError):
        load_split("test")
