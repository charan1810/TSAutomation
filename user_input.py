# user_input.py
import pandas as pd

def choose_column(prompt: str, options: list[str]) -> str:
    """Helper to let the user pick one column from a list."""
    print(f"\n{prompt}")
    for i, col in enumerate(options, 1):
        print(f"  {i}. {col}")
    while True:
        choice = input(f"Enter number (1–{len(options)}): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return options[int(choice)-1]
        print("Invalid choice, try again.")

def gather_user_inputs(df: pd.DataFrame):
    """Ask user to select date, target, grouping, and covariates."""
    cols = df.columns.tolist()
    
    date_col = choose_column("Select the date/time column:", cols)
    # cast to datetime soon
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    target_col = choose_column("Select the numeric target column to forecast:", numeric_cols)
    
    # grouping optional
    non_date_non_target = [c for c in cols if c not in {date_col, target_col}]
    group_cols = [c for c in non_date_non_target if df[c].nunique() < len(df)*0.5]
    group_col = None
    if group_cols:
        ans = input(f"\nDo you have a grouping column (e.g. product_id)? [y/N]: ").strip().lower()
        if ans == 'y':
            group_col = choose_column("Select grouping column:", group_cols)
    
    # covariates optional
    covariates = []
    if len(non_date_non_target) > 0:
        ans = input(f"\nDo you want to select any additional covariate columns? [y/N]: ").strip().lower()
        if ans == 'y':
            print("Enter covariate column names separated by commas:")
            print(f"Available: {non_date_non_target}")
            sel = input("Covariates: ")
            covariates = [c.strip() for c in sel.split(',') if c.strip() in non_date_non_target]
    
    return date_col, target_col, group_col, covariates
