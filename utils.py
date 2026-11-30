import pandas as pd
from pathlib import Path

script_dir = Path(__file__).parent
root_dir = script_dir

def load_dataset(filepath : str):
    df = pd.read_csv(filepath)
    df = df.sort_values(by="unix_time", kind="stable").reset_index(drop=True)
    return df