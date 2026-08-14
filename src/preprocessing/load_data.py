from pathlib import Path
import pandas as pd

# Project Root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA = PROJECT_ROOT / "data" / "raw"

def load_generation_data():
    """
    Load the solar generation dataset
    """
    file_path = RAW_DATA / "Solar_Energy_Generation.csv"
    df = pd.read_csv(file_path)
    return df

def load_weather_data():
    """
    Load weather dataset
    """
    file_path = RAW_DATA / "Weather_Data_reordered_all.csv"
    df = pd.read_csv(file_path)
    return df

def load_site_details():
    """
    Load site metadata.
    """
    file_path = RAW_DATA / "Solar_Site_Details.csv"
    df = pd.read_csv(file_path)
    return df