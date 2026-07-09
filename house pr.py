"""
================================================================================
 HOUSE PRICE PREDICTION USING LINEAR REGRESSION (COLAB OPTIMISED)
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# Set plot style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

# Output folder for plots
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==============================================================================
# STEP 1: DATA COLLECTION
# ==============================================================================
def load_or_create_dataset(path="house_data.csv", n_samples=500, seed=42):
    if os.path.exists(path):
        print(f"[INFO] Loading existing dataset from '{path}'")
        return pd.read_csv(path)

    print(f"[INFO] '{path}' not found. Generating synthetic dataset...")
    rng = np.random.default_rng(seed)

    area = rng.normal(1800, 600, n_samples).clip(400, 5000)
    bedrooms = rng.integers(1, 6, n_samples)
    bathrooms = rng.integers(1, 4, n_samples)
    age = rng.integers(0, 50, n_samples)
    location = rng.choice(["Downtown", "Suburb", "Rural"], n_samples, p=[0.4, 0.4, 0.2])

    location_multiplier = np.where(
        location == "Downtown", 1.5,
        np.where(location == "Suburb", 1.15, 0.85)
    )

    base_price = (
        area * 120
        + bedrooms * 15000
        + bathrooms * 10000
        - age * 800
    )
    price = base_price * location_multiplier + rng.normal(0, 20000, n_samples)
    price = price.clip(30000, None)

    df = pd.DataFrame({
        "area": area.round(1),
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age": age,
        "location": location,
        "price": price.round(0)
    })

    missing_idx = rng.choice(df.index, size=int(0.03 * n_samples), replace=False)
    df.loc[missing_idx, "area"] = np.nan

    df.to_csv(path, index=False)
    print(f"[INFO] Synthetic dataset saved to '{path}' ({n_samples} rows)")
    return df


# ==============================================================================
# STEP 2: DATA CLEANING
# ==============================================================================
def clean_data(df):
    print("\n[STEP 2] Cleaning data...")
    df_clean = df.copy()
    print("Missing values before cleaning:\n", df_clean.isnull().sum())

    for col in df_clean.select_dtypes(include=[np.number]).columns:
        if df_clean[col].isnull().sum() > 0:
            median_val = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(median_val)
            print(f"  -> Filled missing '{col}' values with median ({median_val:.2f})")

    before = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    if len(df_clean) < before:
        print(f"  -> Dropped {before - len(df_clean)} duplicate rows")

    print("Missing values after cleaning:\n", df_clean.isnull().sum())
    return df_clean


# ==============================================================================
# STEP 3: EXPLORATORY DATA ANALYSIS (EDA) -> SHOW LIVE IN COLAB
# ==============================================================================
def perform_eda(df):
    print("\n[STEP 3] Performing EDA...")
    print("\nDataset summary:\n", df.describe())

    plt.figure()
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap of Numeric Features")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png", dpi=120)
    plt.show()  # <--- Forces display in Colab cell output
    plt.close()

    plt.figure()
    sns.scatterplot(data=df, x="area", y="price", hue="location", alpha=0.7)
    plt.title("Area vs Price (colored by Location)")
    plt.xlabel("Area (sq. ft.)")
    plt.ylabel("Price")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/area_vs_price.png", dpi=120)
    plt.show()  # <--- Forces display in Colab cell output
    plt.close()

    plt.figure()
    sns.boxplot(data=df, x="location", y="price")
    plt.title("Price Distribution by Location")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/price_by_location.png", dpi=120)
    plt.show()  # <--- Forces display in Colab cell output
    plt.close()

    plt.figure()
    sns.histplot(df["price"], kde=True, bins=30)
    plt.title("Distribution of House Prices")
    plt.xlabel("Price")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/price_distribution.png", dpi=120)
    plt.show()  # <--- Forces display in Colab cell output
    plt.close()


# ==============================================================================
# STEP 4: ENCODING CATEGORICAL FEATURES -> FIX FOR NEW PANDAS
# ==============================================================================
def encode_features(df):
    print("\n[STEP 4] Encoding categorical features...")
    # dtype=int converts True/False flags into 1/0 for mathematical operations
    df_encoded = pd.get_dummies(df, columns=["location"], drop_first=True, dtype=int)
    print(f"  -> Columns after encoding: {list(df_encoded.columns)}")
    return df_encoded


# ==============================================================================
# STEP 5-7: TRAIN, EVALUATE MODEL
# ==============================================================================
def train_and_evaluate(df_encoded):
    print("\n[STEP 5] Splitting data into train/test sets...")
    X = df_encoded.drop(columns=["price"])
    y = df_encoded["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  -> Train samples: {len(X_train)}, Test samples: {len(X_test)}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\n[STEP 6] Training Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    print("\n[STEP 7] Evaluating model performance...")
    y_pred = model.predict(X_test_scaled)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"  -> Mean Squared Error (MSE)      : {mse:.2f}")
    print(f"  -> Root Mean Squared Error (RMSE): {rmse:.2f}")
    print(f"  -> Mean Absolute Error (MAE)    : {mae:.2f}")
    print(f"  -> R2 Score (Variance Explained) : {r2:.4f}")

    print("\nModel Coefficients:")
    for feature, coef in zip(X.columns, model.coef_):
        print(f"  -> {feature}: {coef:.2f}")
    print(f"  -> Intercept: {model.intercept_:.2f}")

    return model, scaler, X.columns


# ==============================================================================
# STEP 8: PREDICTION DEMO
# ==============================================================================
def prediction_demo(model, scaler, feature_columns):
    print("\n[STEP 8] Running prediction demo for a sample house...")
    
    sample_house = {
        "area": 2100.0,
        "bedrooms": 3,
        "bathrooms": 2,
        "age": 5,
        "location": "Downtown"
    }
    print(f"  -> Input data: {sample_house}")

    df_sample = pd.DataFrame([sample_house])
    df_sample_encoded = pd.get_dummies(df_sample, columns=["location"], dtype=int)
    df_sample_aligned = df_sample_encoded.reindex(columns=feature_columns, fill_value=0)
    
    sample_scaled = scaler.transform(df_sample_aligned)
    predicted_price = model.predict(sample_scaled)
    print(f"\n  ==> Predicted House Price: ${predicted_price[0]:,.2f}")


# ==============================================================================
# PIPELINE EXECUTION
# ==============================================================================
def main():
    print("=" * 80)
    print("STARTING HOUSE PRICE PREDICTION PIPELINE")
    print("=" * 80)
    
    df_raw = load_or_create_dataset()
    df_clean = clean_data(df_raw)
    perform_eda(df_clean)
    df_encoded = encode_features(df_clean)
    
    model, scaler, feature_columns = train_and_evaluate(df_encoded)
    prediction_demo(model, scaler, feature_columns)
    
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 80)

if __name__ == "__main__":
    main()

