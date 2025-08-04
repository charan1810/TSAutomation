# check_data.py
import pandas as pd

def summarize_data(df: pd.DataFrame):
    """Prints a summary: dtypes, null counts, duplicate rows."""
    print("\n=== Column Data Types ===")
    print(df.dtypes.value_counts())
    
    print("\n=== Null Values Per Column ===")
    nulls = df.isnull().sum()
    print(nulls[nulls > 0] if nulls.any() else "No missing values.")
    
    dup_rows = df.duplicated().sum()
    print(f"\nDuplicate rows: {dup_rows} ({dup_rows/len(df)*100:.2f}%)")
    
    # Duplicate column names?
    col_dups = df.columns[df.columns.duplicated()].tolist()
    print(f"\nDuplicate column names: {col_dups or 'None'}")
