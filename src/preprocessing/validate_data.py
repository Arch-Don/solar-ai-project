from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT = PROJECT_ROOT / "data" / "processed" / "cleaned_dataset.csv"


def validate_cleaned_data(df: pd.DataFrame) -> None:
    """
    Validate the cleaned dataset.
    """

    print("=" * 60)
    print("VALIDATING CLEANED DATASET")
    print("=" * 60)

    print("\nDataset Shape")
    print(df.shape)

    print("\nMissing Values")
    print(df.isnull().sum().sort_values(ascending=False))

    print("\nDuplicate Rows")
    print(df.duplicated().sum())

    print("\nNegative Solar Generation")
    print((df["SolarGeneration"] < 0).sum())

    print("\nNighttime Values Imputed")
    print(df["NighttimeImputed"].sum())

    print("\nTimestamp Type")
    print(df["Timestamp"].dtype)

def main():

    df = pd.read_csv(INPUT)

    df["Timestamp"] = pd.to_datetime(df["Timestamp"])

    validate_cleaned_data(df)


if __name__ == "__main__":
    main()