from pathlib import Path
import pandas as pd

from src.preprocessing.load_data import (
    load_generation_data,
    load_weather_data,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT_ROOT / "data" / "processed"

def merge_generation_weather():
    generation = load_generation_data()
    weather = load_weather_data()
    generation["Timestamp"] = pd.to_datetime(generation["Timestamp"])
    weather["Timestamp"] = pd.to_datetime(weather["Timestamp"])

    merged = pd.merge(generation,weather,on=["CampusKey","Timestamp"],how="left")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT / "merged_dataset.csv"
    merged.to_csv(output_file, index=False)
    return merged
if __name__ == "__main__":
    df = merge_generation_weather()
    print(df.head())
    print(df.shape)