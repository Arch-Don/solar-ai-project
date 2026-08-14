import pandas as pd


def clean_weather(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean weather-related columns.

    Strategy
    --------
    - Sort observations by CampusKey and Timestamp.
    - Interpolate missing weather values within each CampusKey.
    - Use bidirectional interpolation so that missing values
      at the beginning and end of each series are also filled.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with cleaned weather variables.
    """

    df = df.copy()

    weather_columns = [
        "AirTemperature",
        "ApparentTemperature",
        "DewPointTemperature",
        "RelativeHumidity",
        "WindSpeed",
    ]

    df = df.sort_values(["CampusKey", "Timestamp"])

    before = df[weather_columns].isnull().sum()

    df[weather_columns] = (
        df.groupby("CampusKey")[weather_columns]
        .transform(
            lambda x: x.interpolate(
                method="linear",
                limit_direction="both"
            )
        )
    )

    after = df[weather_columns].isnull().sum()

    print("\n" + "=" * 60)
    print("WEATHER CLEANING SUMMARY")
    print("=" * 60)

    summary = pd.DataFrame({
        "Missing Before": before,
        "Missing After": after,
        "Filled": before - after
    })

    print(summary)

    return df