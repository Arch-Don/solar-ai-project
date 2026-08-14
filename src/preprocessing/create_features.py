import numpy as np
import pandas as pd
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]

def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create time-based features.
    """

    df = df.copy()

    # Hour cyclical encoding
    df["Hour_sin"] = np.sin(
        2 * np.pi * df["Hour"] / 24
    )

    df["Hour_cos"] = np.cos(
        2 * np.pi * df["Hour"] / 24
    )

    # Month cyclical encoding
    df["Month_sin"] = np.sin(
        2 * np.pi * df["Month"] / 12
    )

    df["Month_cos"] = np.cos(
        2 * np.pi * df["Month"] / 12
    )

    return df


def create_lag_features(
    df: pd.DataFrame,
    lags: list[int] | None = None
) -> pd.DataFrame:
    """
    Create validated lag features for SolarGeneration.
    """

    df = df.copy()

    if lags is None:
        lags = [1, 4, 16, 96, 672]

    df = df.sort_values(
        ["SiteKey", "Timestamp"]
    ).reset_index(drop=True)

    for lag in lags:

        lag_generation = (
            df.groupby("SiteKey")["SolarGeneration"]
              .shift(lag)
        )

        lag_timestamp = (
            df.groupby("SiteKey")["Timestamp"]
              .shift(lag)
        )

        expected_difference = pd.Timedelta(
            minutes=15 * lag
        )

        actual_difference = (
            df["Timestamp"] - lag_timestamp
        )

        valid_lag = (
            actual_difference == expected_difference
        )

        df[f"SolarGeneration_Lag_{lag}"] = (
            lag_generation.where(valid_lag)
        )

    return df

def create_rolling_features(
    df: pd.DataFrame,
    windows: list[int] | None = None
) -> pd.DataFrame:
    """
    Create rolling statistics from previous SolarGeneration values.
    """

    df = df.copy()

    if windows is None:
        windows = [4]

    df = df.sort_values(
        ["SiteKey", "Timestamp"]
    ).reset_index(drop=True)

    previous_generation = (
        df.groupby("SiteKey")["SolarGeneration"]
          .shift(1)
    )

    for window in windows:

        df[f"SolarGeneration_RollingMean_{window}"] = (
            previous_generation
            .groupby(df["SiteKey"])
            .rolling(
                window=window,
                min_periods=window
            )
            .mean()
            .reset_index(level=0, drop=True)
        )

        df[f"SolarGeneration_RollingStd_{window}"] = (
            previous_generation
            .groupby(df["SiteKey"])
            .rolling(
                window=window,
                min_periods=window
            )
            .std()
            .reset_index(level=0, drop=True)
        )

    return df

def create_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived weather-related features.
    """

    df = df.copy()

    df = df.drop(
    columns=["WindDirection"]
)

    # Temperature-humidity interaction
    df["Temperature_Humidity_Interaction"] = (
        df["AirTemperature"] *
        df["RelativeHumidity"]
    )

    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Execute the complete feature-engineering pipeline.
    """

    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])

    # Time features
    df = create_time_features(df)

    # Lag features
    df = create_lag_features(df)

    # Rolling features
    df = create_rolling_features(df)

    # Weather features
    df = create_weather_features(df)

    output_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "feature_engineered_dataset.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    print(f"\nSaved to: {output_path}")

    return df