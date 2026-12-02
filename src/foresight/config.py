"""Project configuration, loaded from environment variables and an optional `.env` file."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

YearRange = Annotated[tuple[int, int], NoDecode]

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """All runtime configuration in one place.

    Every field can be overridden with an upper-case environment variable of the
    same name, e.g. ``PREDICTION_HORIZON=4``.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- External APIs -----------------------------------------------------
    sec_user_agent: str = Field(
        default="",
        description="SEC requires a descriptive User-Agent: '<app or name> <contact email>'.",
    )
    fred_api_key: str = Field(default="", description="Free key from fred.stlouisfed.org.")

    # --- Local storage -----------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    mlflow_tracking_uri: str = Field(
        default="",
        description="MLflow tracking URI; empty means a SQLite file in artifacts_dir.",
    )
    serving_quarters: int = Field(
        default=12, ge=1, description="Recent quarters kept in the API's feature snapshot."
    )

    # --- Modelling ---------------------------------------------------------
    prediction_horizon: int = Field(default=2, ge=1, le=8, description="Quarters ahead.")
    distress_min_signals: int = Field(
        default=4, ge=1, le=5, description="Warning signals (of 5) that define distress."
    )
    min_total_assets: float = Field(
        default=1e9, ge=0, description="Modelling universe: total assets at quarter t (USD)."
    )
    credit_horizon: int = Field(
        default=4, ge=1, le=8, description="Quarters ahead for the bankruptcy label."
    )
    credit_cooldown: int = Field(
        default=8, ge=1, description="Quarters without a filing before a new bankruptcy episode."
    )
    credit_min_total_assets: float = Field(
        default=2.5e8, ge=0, description="Universe for the bankruptcy model (more events)."
    )
    train_years: YearRange = (2010, 2019)
    val_years: YearRange = (2020, 2021)
    test_years: YearRange = (2022, 2023)
    random_seed: int = 42

    @field_validator("train_years", "val_years", "test_years", mode="before")
    @classmethod
    def _parse_year_range(cls, value: object) -> object:
        """Accept '2010,2019' strings from the environment."""
        if isinstance(value, str):
            start, end = (int(part) for part in value.split(","))
            return (start, end)
        return value

    @model_validator(mode="after")
    def _check_splits(self) -> "Settings":
        """Ensure splits are ordered and non-overlapping in time."""
        for name, (start, end) in {
            "train_years": self.train_years,
            "val_years": self.val_years,
            "test_years": self.test_years,
        }.items():
            if start > end:
                raise ValueError(f"{name} start {start} is after end {end}")
        if not (self.train_years[1] < self.val_years[0] and self.val_years[1] < self.test_years[0]):
            raise ValueError("train/val/test year ranges must be strictly increasing")
        return self

    # --- Derived paths -----------------------------------------------------
    @property
    def raw_dir(self) -> Path:
        """Untouched downloads (SEC bulk zip, FRED json)."""
        return self.data_dir / "raw"

    @property
    def interim_dir(self) -> Path:
        """Parsed but not yet modelled data."""
        return self.data_dir / "interim"

    @property
    def processed_dir(self) -> Path:
        """Model-ready tables."""
        return self.data_dir / "processed"

    @property
    def mlflow_uri(self) -> str:
        """Tracking URI for training runs."""
        default = f"sqlite:///{(self.artifacts_dir / 'mlflow.db').as_posix()}"
        return self.mlflow_tracking_uri or default

    @property
    def warehouse_path(self) -> Path:
        """Local DuckDB warehouse file."""
        return self.data_dir / "foresight.duckdb"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached settings instance."""
    return Settings()
