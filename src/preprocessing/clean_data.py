from pathlib import Path
import pandas as pd

from src.preprocessing.clean_weather import clean_weather
from src.preprocessing.clean_generation import clean_generation

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT = PROJECT_ROOT / "data" / "processed" / "merged_dataset.csv"
OUTPUT = PROJECT_ROOT / "data" / "processed" / "cleaned_dataset.csv"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Execute the complete data cleaning pipeline.

    Pipeline
    --------
    1. Convert Timestamp to datetime.
    2. Remove duplicate rows.
    3. Sort data.
    4. Create basic time features.
    5. Clean weather variables.
    6. Clean SolarGeneration.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    pd.DataFrame
        Fully cleaned DataFrame.
    """

    df = df.copy()

    print("\n" + "=" * 60)
    print("STARTING DATA CLEANING")
    print("=" * 60)

    # ---------------------------------------------------
    # Convert Timestamp
    # ---------------------------------------------------
    print("\nConverting Timestamp to datetime...")

    df["Timestamp"] = pd.to_datetime(df["Timestamp"])

    # ---------------------------------------------------
    # Remove duplicate rows
    # ---------------------------------------------------
    duplicates = df.duplicated().sum()

    print(f"Duplicate rows found: {duplicates:,}")

    if duplicates > 0:
        df = df.drop_duplicates()
        print("Duplicate rows removed.")

    # ---------------------------------------------------
    # Sort observations
    # ---------------------------------------------------
    df = df.sort_values(
        ["CampusKey", "SiteKey", "Timestamp"]
    ).reset_index(drop=True)

    # ---------------------------------------------------
    # Basic time features
    # ---------------------------------------------------
    print("\nCreating basic time features...")

    df["Hour"] = df["Timestamp"].dt.hour
    df["Day"] = df["Timestamp"].dt.day
    df["Month"] = df["Timestamp"].dt.month
    df["Year"] = df["Timestamp"].dt.year
    df["DayOfWeek"] = df["Timestamp"].dt.dayofweek

    # ---------------------------------------------------
    # Weather cleaning
    # ---------------------------------------------------
    df = clean_weather(df)

    # ---------------------------------------------------
    # Solar generation cleaning
    # ---------------------------------------------------
    df = clean_generation(df)

    print("\n" + "=" * 60)
    print("DATA CLEANING COMPLETED")
    print("=" * 60)

    print(f"\nFinal dataset shape: {df.shape}")

    print("\nRemaining missing values:")

    print(
        df.isnull()
        .sum()
        .sort_values(ascending=False)
    )

    return df


def main():
    """
    Run the complete cleaning pipeline.
    """

    print("=" * 60)
    print("SOLAR AI PROJECT")
    print("DATA CLEANING PIPELINE")
    print("=" * 60)

    print("\nLoading merged dataset...")

    df = pd.read_csv(INPUT)

    print(f"Original dataset shape: {df.shape}")

    df = clean_data(df)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT, index=False)

    print("\nCleaned dataset successfully saved.")

    print(f"\nLocation:\n{OUTPUT}")


if __name__ == "__main__":
    main()