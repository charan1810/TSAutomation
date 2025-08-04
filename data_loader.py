# data_loader.py
import pandas as pd
import os
from check_data import summarize_data
from user_input import gather_user_inputs

def load_csv(file_path: str) -> pd.DataFrame:
    """Loads CSV trying common separators/encodings."""
    seps = [',',';','\t','|']
    encs = ['utf-8','latin-1','cp1252']
    df = None
    for sep in seps:
        for enc in encs:
            try:
                tmp = pd.read_csv(file_path, sep=sep, encoding=enc)
                if tmp.shape[1] > 1:
                    df = tmp; break
            except:
                continue
        if df is not None: break
    if df is None:
        raise ValueError(f"Could not parse {file_path}")
    print(f"Loaded '{file_path}' with {df.shape[0]} rows × {df.shape[1]} cols")
    return df

def prepare_data(file_path: str):
    """Loads data, summarizes, then collects user inputs."""
    df = load_csv(file_path)
    summarize_data(df)
    
    date_col, target_col, group_col, covariates = gather_user_inputs(df)
    
    # parse date
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df = df.dropna(subset=[date_col, target_col])
    df = df.sort_values(date_col)
    
    return df, date_col, target_col, group_col, covariates
