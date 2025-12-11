
"""features.py
Feature engineering and target creation utilities.
Functions:
- create_features(df)
- create_targets(df, r=0.08, t=5)
"""
import pandas as pd

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Price per sqft (if accidentally removed)
    if 'Price_per_SqFt' not in df.columns and ('Price_in_Lakhs' in df.columns and 'Size_in_SqFt' in df.columns):
        df['Price_per_SqFt'] = (df['Price_in_Lakhs']*100000) / df['Size_in_SqFt'].replace({0: pd.NA})

    # Amenities count
    if 'Amenities' in df.columns:
        def count_amen(x):
            try:
                if pd.isna(x) or str(x).strip()=='':
                    return 0
                return len([t for t in str(x).split(',') if t.strip()!=''])
            except:
                return 0
        df['amenities_count'] = df['Amenities'].apply(count_amen)
    else:
        df['amenities_count'] = 0

    # Flags
    df['is_furnished'] = df.get('Furnished_Status','Unknown').apply(lambda x: 1 if str(x).lower().startswith('f') or 'full' in str(x).lower() else 0)
    df['has_parking'] = df.get('Parking_Space',0).fillna(0).apply(lambda x: 1 if x>0 else 0)
    df['is_ready_to_move'] = df.get('Availability_Status','').apply(lambda x: 1 if 'available' in str(x).lower() or 'ready' in str(x).lower() else 0)

    # Location medians (group features)
    if 'City' in df.columns and 'Price_in_Lakhs' in df.columns and 'Price_per_SqFt' in df.columns:
        df['city_median_price'] = df.groupby('City')['Price_in_Lakhs'].transform('median')
        df['city_median_psf'] = df.groupby('City')['Price_per_SqFt'].transform('median')
    else:
        df['city_median_price'] = df.get('Price_in_Lakhs', 0)
        df['city_median_psf'] = df.get('Price_per_SqFt', 0)

    # Simple score for schools/hospitals
    df['school_hospital_score'] = (df.get('Nearby_Schools',0).fillna(0) + df.get('Nearby_Hospitals',0).fillna(0))
    return df

def create_targets(df: pd.DataFrame, r: float = 0.08, t: int = 5) -> pd.DataFrame:
    df = df.copy()
    # Regression target: baseline future price using fixed annual rate
    if 'Price_in_Lakhs' not in df.columns:
        raise ValueError('Price_in_Lakhs required for target creation')
    df['future_price_5y'] = df['Price_in_Lakhs'] * ((1 + r) ** t)

    # Classification target: invest score using simple rules
    df['cheap_vs_city_median'] = (df['Price_in_Lakhs'] <= df['city_median_price'] * 0.95).astype(int)
    df['cheap_psf_vs_city'] = (df['Price_per_SqFt'] <= df['city_median_psf'] * 0.95).astype(int)
    df['bhk_ge_3'] = (df.get('BHK',0) >= 3).astype(int)
    df['r_to_move_flag'] = df['is_ready_to_move']

    df['invest_score'] = (0.45*df['cheap_vs_city_median'] + 0.25*df['cheap_psf_vs_city'] + 0.2*df['bhk_ge_3'] + 0.1*df['r_to_move_flag'])
    df['good_investment_label'] = (df['invest_score'] >= 0.5).astype(int)
    return df
