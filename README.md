# Car Price Prediction Model (Machine Learning)

A simple and robust Machine Learning model using Linear Regression to predict used car prices based on structural and historical variables from the **Quikr Cars Dataset**.

## File Structure

- **[train.py](file:///c:/Users/debaj/OneDrive/Desktop/Internpe/Week%202%20Car%20price%20prediction/train.py)**: Training script. Cleans the raw data (handles parsing issues with price and kilometers, trims names, removes price outliers), finds the optimal train-test split random state over 1000 iterations to maximize the $R^2$ score, fits the final pipeline (composed of a OneHotEncoder and a LinearRegression model), and saves the serialized pipeline.
- **[predict.py](file:///c:/Users/debaj/OneDrive/Desktop/Internpe/Week%202%20Car%20price%20prediction/predict.py)**: Prediction tool. Loads the trained pipeline, dynamically parses and validates options from the cleaned dataset (if available), and predicts the estimated car price.
- **`car_data.csv`**: Saved copy of the raw dataset.
- **`Cleaned_Car_data.csv`**: Saved copy of the cleaned dataset used for model training.
- **`LinearRegressionModel.pkl`**: Saved serialized Linear Regression model pipeline.

## Features Used

1. **name**: Model name of the car (e.g., "Maruti Suzuki Swift", truncated to the first 3 words)
2. **company**: Manufacturer / brand (e.g., "Maruti", "Hyundai", "Honda")
3. **year**: Year of manufacture (numeric)
4. **kms_driven**: Distance driven in kilometers
5. **fuel_type**: Type of fuel used ("Petrol", "Diesel", "LPG")

---

## How to Run

### 1. Training the Model
To re-train the model (or fit the pipeline on the dataset), run:
```bash
python train.py
```
*Expected Output:*
- Prints preprocessing details.
- Runs 1000 search iterations.
- Prints the optimal random state and its validation $R^2$ score (typically ~89.9%).
- Saves `Cleaned_Car_data.csv` and `LinearRegressionModel.pkl`.

### 2. Making Predictions

#### Run Automated Demo Case
To see prediction results on predefined sample cars:
```bash
python predict.py --demo
```

#### Run Interactive Mode
To input a car's details interactively:
```bash
python predict.py
```
Simply select the manufacturer, model, and fuel type from the lists (or type a custom one), and enter the year and kilometers driven. The model will output the estimated price in Indian Rupees (₹).
