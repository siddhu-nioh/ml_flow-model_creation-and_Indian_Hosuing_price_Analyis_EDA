
"""data_cleaning.py
Functions to load, clean, and save the dataset.
Usage:
    python -m src.data_cleaning --input /path/to/india_housing_prices.csv --output /path/to/cleaned.csv
"""
import argparse
import pandas as pd
from datetime import datetime
import os

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df.copy()

    # Drop duplicate IDs if present
    if 'ID' in df_clean.columns:
        df_clean = df_clean.drop_duplicates(subset='ID')

    # Convert numeric columns
    to_numeric = ['Price_in_Lakhs', 'Size_in_SqFt', 'Price_per_SqFt', 'Year_Built', 'Floor_No', 'Total_Floors', 'Nearby_Schools', 'Nearby_Hospitals', 'Parking_Space', 'Age_of_Property']
    for c in to_numeric:
        if c in df_clean.columns:
            df_clean[c] = pd.to_numeric(df_clean[c], errors='coerce')

    # Compute Price_per_SqFt if missing
    if 'Price_per_SqFt' in df_clean.columns:
        mask = df_clean['Price_per_SqFt'].isnull() & df_clean['Price_in_Lakhs'].notnull() & df_clean['Size_in_SqFt'].notnull() & (df_clean['Size_in_SqFt'] > 0)
        df_clean.loc[mask, 'Price_per_SqFt'] = (df_clean.loc[mask, 'Price_in_Lakhs'] * 100000) / df_clean.loc[mask, 'Size_in_SqFt']

    # Age_of_Property: compute from Year_Built if missing
    current_year = datetime.now().year
    if 'Age_of_Property' not in df_clean.columns and 'Year_Built' in df_clean.columns:
        df_clean['Age_of_Property'] = current_year - df_clean['Year_Built']

    # Basic categorical cleaning: strip spaces and standardize case
    for c in ['Property_Type', 'Furnished_Status', 'Availability_Status', 'Owner_Type', 'City', 'Locality']:
        if c in df_clean.columns:
            df_clean[c] = df_clean[c].astype(str).str.strip().replace({'nan':'Unknown'})

    # Impute numeric columns with median (simple baseline)
    num_cols = df_clean.select_dtypes(include=['float','int']).columns.tolist()
    for c in num_cols:
        if df_clean[c].isnull().sum() > 0:
            df_clean[c].fillna(df_clean[c].median(), inplace=True)

    # Impute categorical with 'Unknown'
    cat_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
    for c in cat_cols:
        df_clean[c].fillna('Unknown', inplace=True)

    return df_clean

def main(input_path: str, output_path: str):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
    df = pd.read_csv(input_path)
    df_clean = clean_data(df)
    df_clean.to_csv(output_path, index=False)
    print(f"Saved cleaned data to: {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Clean india housing dataset')
    parser.add_argument('--input', required=True, help='Path to input CSV')
    parser.add_argument('--output', required=True, help='Path to cleaned output CSV')
    args = parser.parse_args()
    main(args.input, args.output)
