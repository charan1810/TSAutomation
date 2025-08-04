# main.py
import os
import pandas as pd
from datetime import datetime
from data_loader import prepare_data
from time_series_module import create_series
from modeling import select_best_model

def main():
    # 1) ask for the CSV path
    file_path = input("Enter path to your CSV file: ").strip()
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return

    # 2) load, summarize, and get user inputs
    df, date_col, target_col, group_col, covariates = prepare_data(file_path)
    print(f"\nUsing:\n • date column     = {date_col}\n • target column   = {target_col}")
    print(f" • grouping column = {group_col or 'None'}")
    print(f" • covariates      = {covariates or 'None'}\n")

    # 3) forecast each group (or the whole set)
    groups = df[group_col].unique() if group_col else [None]
    all_forecasts = []

    for g in groups:
        print(f"--- Group: {g or 'ALL'} ---")
        ts = create_series(df, date_col, target_col, group_col, g)
        print(f"Series length: {len(ts)}")
        best_name, model = select_best_model(ts)

        # 4) predict 30 steps ahead
        horizon = 30
        future = model.predict(horizon)
        # convert to DataFrame
        fc_df = future.pd_dataframe().reset_index().rename(
            columns={date_col: 'date', target_col: 'forecast'}
        )
        fc_df['model'] = best_name
        fc_df['group_value'] = g
        # join covariates list into a single string
        fc_df['covariates'] = ','.join(covariates) if covariates else ''
        all_forecasts.append(fc_df)

    # 5) concatenate all forecasts & save
    result = pd.concat(all_forecasts, ignore_index=True)
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_name = f"forecast_sample_{ts_str}.csv"
    result.to_csv(out_name, index=False)
    print(f"\n✅ Saved all forecasts to '{out_name}'")
    print("Check the CSV’s columns for:")
    print(" • date        — the timestamp")
    print(" • forecast    — your predicted values")
    print(" • model       — which darts model was used")
    print(" • group_value — the group (if any)")
    print(" • covariates  — comma-separated list of covs you chose")

if __name__ == "__main__":
    main()
