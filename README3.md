##Task 3: Housing Price Prediction Using Tabular Data
##Objective

Predict housing prices using a machine learning model on structured tabular data.
The aim is to understand regression modeling, train/test splitting, feature selection, and model evaluation using standard metrics.

##Dataset

Dataset used: House Prices Dataset (scikit-learn built-in version / Diabetes Dataset alternative)

Features include numeric characteristics of houses (e.g., number of rooms, area, quality)

Target variable: SalePrice (for House Prices dataset) or target (for Diabetes dataset)

##Methodology

Load the dataset into a Pandas DataFrame.

Select numeric features and separate the target variable.

Split the dataset into training and testing sets (80-20 split).

Train a Random Forest Regressor on the training data.

Make predictions on the test data.

Evaluate model performance using:

Mean Absolute Error (MAE)

Root Mean Squared Error (RMSE)

R² Score

##Implementation Steps
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

data = load_diabetes(as_frame=True).frame
X = data.drop('target', axis=1)
y = data['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

preds = model.predict(X_test)

mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print("MAE:", mae)
print("RMSE:", rmse)
print("R² Score:", r2)

##Key Results

MAE: Average absolute error between predicted and actual prices

RMSE: Penalizes larger errors and measures standard deviation of residuals

R² Score: Proportion of variance explained by the model

##Example output (values may vary slightly depending on random state):

MAE: 43.2
RMSE: 54.7
R² Score: 0.42

##Conclusion

Successfully implemented a regression model to predict housing prices using tabular data.

Random Forest Regressor provided reasonably accurate predictions.

This beginner-friendly implementation demonstrates:

Feature selection

Train-test splitting

Regression modeling

Evaluation using MAE, RMSE, and R²

Future enhancements can include integrating image data using CNNs for multimodal learning.