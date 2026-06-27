import os
import sys
import pickle
import pandas as pd
import numpy as np

def load_resources():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "LinearRegressionModel.pkl")
    data_path = os.path.join(base_dir, "Cleaned_Car_data.csv")
    
    if not os.path.exists(model_path):
        print("Error: Trained model file 'LinearRegressionModel.pkl' not found!")
        print("Please run 'train.py' first to train and serialize the model.")
        sys.exit(1)
        
    with open(model_path, "rb") as f:
        model = pickle.load(f)
        
    df = None
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        print("Warning: 'Cleaned_Car_data.csv' not found. Dynamic auto-complete validation will be disabled.")
        
    return model, df

def get_prediction(model, name, company, year, kms_driven, fuel_type):
    # Construct input DataFrame matching X columns: ['name', 'company', 'year', 'kms_driven', 'fuel_type']
    input_df = pd.DataFrame([[name, company, year, kms_driven, fuel_type]], 
                            columns=['name', 'company', 'year', 'kms_driven', 'fuel_type'])
    prediction = model.predict(input_df)[0]
    return prediction

def run_demo(model):
    print("\n==================================================")
    print("--- Running Demo Prediction on Sample Car Cases ---")
    print("==================================================")
    
    samples = [
        {
            "name": "Maruti Suzuki Swift",
            "company": "Maruti",
            "year": 2019,
            "kms_driven": 100,
            "fuel_type": "Petrol"
        },
        {
            "name": "Mahindra Jeep CL550",
            "company": "Mahindra",
            "year": 2006,
            "kms_driven": 40,
            "fuel_type": "Diesel"
        },
        {
            "name": "Hyundai Grand i10",
            "company": "Hyundai",
            "year": 2014,
            "kms_driven": 28000,
            "fuel_type": "Petrol"
        }
    ]
    
    for idx, sample in enumerate(samples, 1):
        pred_price = get_prediction(model, sample["name"], sample["company"], sample["year"], sample["kms_driven"], sample["fuel_type"])
        print(f"\nCar {idx}: {sample['name']} ({sample['company']})")
        print(f"Details: Year: {sample['year']} | KMs: {sample['kms_driven']:,} | Fuel: {sample['fuel_type']}")
        # Format price with commas (approximate INR style)
        if pred_price < 0:
            print("Predicted Price: Rs. 0 (Model predicted negative price due to low year/high KMs)")
        else:
            print(f"Predicted Price: Rs. {pred_price:,.2f}")
    print("\n==================================================")

def select_from_list(prompt_text, items):
    """Helper to display a numbered list and get selection"""
    print(f"\n{prompt_text}")
    # Print in columns if there are many items to save screen space
    cols = 3
    for idx, item in enumerate(items):
        print(f"{idx+1:2d}. {item:<25}", end="")
        if (idx + 1) % cols == 0:
            print()
    if len(items) % cols != 0:
        print()
        
    while True:
        try:
            choice = input(f"Select option number (1-{len(items)}) or type custom value: ").strip()
            if not choice:
                # Default to first item
                return items[0]
            if choice.isdigit():
                val = int(choice)
                if 1 <= val <= len(items):
                    return items[val - 1]
                else:
                    print(f"Please enter a number between 1 and {len(items)}.")
            else:
                # User typed a custom string
                return choice
        except (ValueError, IndexError):
            print("Invalid input. Please try again.")

def main():
    model, df = load_resources()
    
    # Check if --demo flag is passed
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        run_demo(model)
        return
        
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    print("\n==================================================")
    print("        CAR PRICE PREDICTION TOOL (ML)            ")
    print("==================================================")
    print("To run in automated demo mode, use: python predict.py --demo")
    print("Otherwise, follow the prompts below to predict a car price:\n")
    
    # Check if df is loaded for dynamic autocomplete selection lists
    if df is not None:
        # Get unique list of companies
        companies = sorted(df['company'].unique())
        company = select_from_list("Select Car Manufacturer / Company:", companies)
        
        # Get unique car names for this company
        company_cars = df[df['company'] == company]
        if not company_cars.empty:
            car_names = sorted(company_cars['name'].unique())
            # Add option to type custom if they want
            car_name = select_from_list(f"Select Car Model for {company}:", car_names)
        else:
            car_name = input(f"Enter Car Model Name (e.g. {company} i10): ").strip()
            
        # Get unique fuel types
        fuel_types = sorted(df['fuel_type'].unique())
        fuel_type = select_from_list("Select Fuel Type:", fuel_types)
    else:
        # Fallback if CSV is not available
        company = input("Enter Manufacturer/Company (e.g. Maruti, Hyundai, Honda): ").strip() or "Maruti"
        car_name = input("Enter Car Model Name (e.g. Maruti Suzuki Swift): ").strip() or "Maruti Suzuki Swift"
        fuel_type = input("Enter Fuel Type (Petrol, Diesel, LPG): ").strip() or "Petrol"
        
    # Get Year of manufacture
    while True:
        year_str = input("\nEnter Year of Manufacture (e.g. 2018): ").strip() or "2018"
        if year_str.isdigit():
            year = int(year_str)
            if 1980 <= year <= 2026:
                break
            else:
                print("Please enter a reasonable year (1980 - 2026).")
        else:
            print("Please enter a numeric year.")
            
    # Get Kilometers driven
    while True:
        kms_str = input("Enter Kilometers Driven (e.g. 35000): ").strip() or "35000"
        try:
            # support commas in input
            kms_str_clean = kms_str.replace(',', '')
            kms_driven = int(kms_str_clean)
            if kms_driven >= 0:
                break
            else:
                print("Kilometers driven cannot be negative.")
        except ValueError:
            print("Please enter a numeric value.")
            
    # Run prediction
    pred_price = get_prediction(model, car_name, company, year, kms_driven, fuel_type)
    
    print("\n==================================================")
    print("               PREDICTION RESULT                  ")
    print("==================================================")
    print(f"Manufacturer:  {company}")
    print(f"Model Name:    {car_name}")
    print(f"Year:          {year}")
    print(f"KMs Driven:    {kms_driven:,} kms")
    print(f"Fuel Type:     {fuel_type}")
    print("--------------------------------------------------")
    
    if pred_price < 0:
        print("Estimated Price: Rs. 0 (Model predicted negative price due to high age/mileage)")
        print("Note: The linear relationship estimated this car is fully depreciated.")
    else:
        print(f"Estimated Price: Rs. {pred_price:,.2f}")
    print("==================================================")

if __name__ == "__main__":
    main()
