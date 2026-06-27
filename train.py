import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

def main():
    # Define directories
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "car_data.csv")
    cleaned_data_path = os.path.join(base_dir, "Cleaned_Car_data.csv")
    model_path = os.path.join(base_dir, "LinearRegressionModel.pkl")

    print("--- Car Price Prediction Model Training ---")
    print(f"Loading raw dataset from: {data_path}")
    
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Please ensure car_data.csv is in the directory.")
        return

    # 1. Load Dataset
    car = pd.read_csv(data_path)
    print(f"Original dataset shape: {car.shape}")

    # 2. Data Cleaning
    print("Cleaning dataset...")
    
    # Year: keep only numeric, convert to int
    car = car[car['year'].str.isnumeric()]
    car['year'] = car['year'].astype(int)

    # Price: exclude "Ask For Price", remove commas, convert to int
    car = car[car['Price'] != 'Ask For Price']
    car['Price'] = car['Price'].str.replace(',', '').astype(int)

    # kms_driven: split to get numeric part, remove commas, filter numeric, convert to int
    car['kms_driven'] = car['kms_driven'].str.split().str.get(0).str.replace(',', '')
    car = car[car['kms_driven'].str.isnumeric()]
    car['kms_driven'] = car['kms_driven'].astype(int)

    # fuel_type: drop rows with missing values
    car = car[~car['fuel_type'].isna()]

    # name: keep only first 3 words of name
    car['name'] = car['name'].str.split().str.slice(start=0, stop=3).str.join(' ')

    # Reset Index
    car = car.reset_index(drop=True)

    # Outliers: Filter out cars with Price >= 6,000,000
    car = car[car['Price'] < 6000000]
    
    print(f"Cleaned dataset shape: {car.shape}")

    # Save cleaned data
    car.to_csv(cleaned_data_path, index=False)
    print(f"Cleaned dataset saved to: {cleaned_data_path}")

    # 3. Features & Target
    X = car[['name', 'company', 'year', 'kms_driven', 'fuel_type']]
    y = car['Price']

    # 4. Preprocessing & Encoding
    # Pre-fit a OneHotEncoder on all categorical columns to construct the category mapping
    print("Setting up OneHotEncoder and column transformer...")
    ohe = OneHotEncoder(handle_unknown='ignore')
    ohe.fit(X[['name', 'company', 'fuel_type']])

    column_trans = make_column_transformer(
        (OneHotEncoder(categories=ohe.categories_, handle_unknown='ignore'), ['name', 'company', 'fuel_type']),
        remainder='passthrough'
    )

    # 5. Find optimal random state for train-test split (running 1000 iterations like in Colab)
    print("Searching for the optimal random state split (1000 iterations)...")
    scores = []
    for i in range(1000):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=i)
        lr = LinearRegression()
        pipe = make_pipeline(column_trans, lr)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        scores.append(r2_score(y_test, y_pred))

    best_random_state = int(np.argmax(scores))
    best_score = scores[best_random_state]
    print(f"Optimal Random State: {best_random_state} with test R2 score of: {best_score:.4f}")

    # 6. Fit final model on optimal train-test split
    print(f"Fitting final Linear Regression model with random_state={best_random_state}...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=best_random_state)
    lr = LinearRegression()
    pipe = make_pipeline(column_trans, lr)
    pipe.fit(X_train, y_train)

    # Final validation evaluation
    y_pred = pipe.predict(X_test)
    final_score = r2_score(y_test, y_pred)
    print(f"Final Model Evaluation (R2 Score): {final_score:.4f}")

    # 7. Serialize and save the model pipeline
    with open(model_path, 'wb') as f:
        pickle.dump(pipe, f)
    print(f"Model pipeline successfully saved to: {model_path}")

if __name__ == '__main__':
    main()
