import glob
import os
import pandas as pd

raw_path = r'E:\CIC-IOV\decimal'
output_csv = r'D:\A-TVAE-CAN-Intrusion-Detection\data\cic_iov_2024_sanitized.csv'

all_files = sorted(glob.glob(os.path.join(raw_path, "decimal_*.csv")))
df_list = []
for filename in all_files:
    df = pd.read_csv(filename)
    df['label'] = 'Benign' if 'benign' in os.path.basename(filename).lower() else 'Attack'
    df_list.append(df)

master_df = pd.concat(df_list, ignore_index=True).drop_duplicates().reset_index(drop=True)
os.makedirs(os.path.dirname(output_csv), exist_ok=True)
master_df.to_csv(output_csv, index=False)

print(f"Saved {master_df.shape[0]} unique rows and {master_df.shape[1]} columns to {output_csv}")