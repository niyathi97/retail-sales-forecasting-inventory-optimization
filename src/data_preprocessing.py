import pandas as pd
import numpy as np

def load_data(file_path):
    """
    Load dataset
    """
    df = pd.read_csv(file_path)
    print("✅ Data Loaded Successfully")
    print("Shape:", df.shape)
    return df


def basic_checks(df):
    """
    Perform data quality checks
    """
    print("\n🔍 BASIC DATA CHECKS")

    # Check columns
    print("\nColumns:", df.columns.tolist())

    # Check missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Check duplicates
    duplicates = df.duplicated().sum()
    print("\nDuplicate Rows:", duplicates)

    # Check negative sales
    if 'sales' in df.columns:
        negative_sales = (df['sales'] < 0).sum()
        print("Negative Sales Values:", negative_sales)

    return df


def preprocess_data(df):
    """
    Basic preprocessing
    """

    print("\n🧹 PREPROCESSING STARTED")

    # Convert date column
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])

    # Sort by date
    df = df.sort_values('date')

    # Fill missing values
    df = df.ffill()
    print("✅ Preprocessing Completed")

    return df


if __name__ == "__main__":
    # File path
    file_path = "data/raw/train.csv"

    # Load data
    df = load_data(file_path)

    # Checks
    df = basic_checks(df)

    # Preprocess
    df = preprocess_data(df)

    # Save processed data
    df.to_csv("data/processed/cleaned_data.csv", index=False)

    print("\n📁 Cleaned data saved in data/processed/")