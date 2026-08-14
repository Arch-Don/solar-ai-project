import pandas as pd


def clean_generation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean SolarGeneration.

    Strategy
    --------
    - Replace missing SolarGeneration values with 0 only
      during nighttime (22:00–04:59).
    - Preserve daytime missing values.
    - Create an audit column indicating which rows were imputed.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.
    """

    df = df.copy()

    if "Hour" not in df.columns:
        raise ValueError(
            "'Hour' column not found. "
            "Run basic preprocessing before clean_generation()."
        )

    before = df["SolarGeneration"].isnull().sum()

    night_mask = (
        (df["Hour"] <= 4) |
        (df["Hour"] >= 22)
    )

    missing_night = (
        night_mask &
        df["SolarGeneration"].isna()
    )

    df["NighttimeImputed"] = False

    df.loc[
        missing_night,
        "SolarGeneration"
    ] = 0

    df.loc[
        missing_night,
        "NighttimeImputed"
    ] = True

    after = df["SolarGeneration"].isnull().sum()

    print("\n" + "=" * 60)
    print("SOLAR GENERATION CLEANING SUMMARY")
    print("=" * 60)

    print(f"Missing before cleaning : {before:,}")
    print(f"Nighttime values filled : {missing_night.sum():,}")
    print(f"Missing after cleaning  : {after:,}")
    print(f"Remaining percentage    : {after / len(df) * 100:.2f}%")

    return df