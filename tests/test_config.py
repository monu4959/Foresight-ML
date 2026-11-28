import pytest
from pydantic import ValidationError

from foresight.config import Settings


def test_defaults_are_valid():
    s = Settings(_env_file=None)
    assert s.prediction_horizon == 2
    assert s.train_years[1] < s.val_years[0] < s.test_years[0]


def test_year_range_parsed_from_env(monkeypatch):
    monkeypatch.setenv("TRAIN_YEARS", "2008,2015")
    monkeypatch.setenv("VAL_YEARS", "2016,2017")
    s = Settings(_env_file=None)
    assert s.train_years == (2008, 2015)
    assert s.val_years == (2016, 2017)


def test_overlapping_splits_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, train_years=(2010, 2020), val_years=(2020, 2021))


def test_reversed_range_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, test_years=(2024, 2022))


def test_derived_paths(tmp_path):
    s = Settings(_env_file=None, data_dir=tmp_path)
    assert s.raw_dir == tmp_path / "raw"
    assert s.warehouse_path.suffix == ".duckdb"


def test_label_and_universe_defaults():
    s = Settings(_env_file=None)
    assert s.distress_min_signals == 4
    assert s.min_total_assets == 1e9
