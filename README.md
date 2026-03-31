# Marine Environmental Management: Neural Network Prediction of Copepod Proportions

This project applies a neural network model to predict the proportions of **NORTHERN** and **SOUTHERN** copepods using marine environmental variables, mainly **temperature** and **dissolved oxygen**.

The study is based on hydrological and biological data collected from the coastal waters off **Newport, Oregon**, where researchers have monitored oceanographic conditions for more than 20 years. The goal of this project is to explore how environmental changes affect copepod composition and to demonstrate how machine learning can support marine ecosystem analysis.

## Project Background

Copepods are important indicators of marine ecosystem health. Changes in the proportions of northern and southern copepod groups can reflect shifts in ocean conditions, climate variability, and food web quality.

In this project:

- **Temperature** and **dissolved oxygen** are used as input features
- **NORTHERN** and **SOUTHERN** copepod proportions are used as prediction targets
- A **neural network** is trained to learn the relationship between ocean conditions and copepod distribution

## Dataset

The dataset used in this project is:

- `TempOxyNoSo-10232023.csv`

Main variables include:

- `AvgOfTemperature`
- `AvgOfOxygen`
- `NORTHERN`
- `SOUTHERN`

## Methods

The workflow of this project includes:

1. **Data Loading**
   - Read the CSV file using `pandas`

2. **Missing Value Handling**
   - Check for missing values
   - Fill missing values in `AvgOfTemperature` and `AvgOfOxygen` using mean imputation
   - Replace any remaining missing values with 0 if necessary

3. **Feature Scaling**
   - Standardize input variables using `StandardScaler`

4. **Target Transformation**
   - Apply `log10(x + 1)` transformation to `NORTHERN` and `SOUTHERN`

5. **Train-Test Split**
   - Split the dataset into training and testing sets

6. **Model Building**
   - Build a multi-layer neural network using Keras
   - Hidden layers:
     - 128 neurons, ReLU
     - 64 neurons, ReLU
     - 32 neurons, ReLU
   - Output layer:
     - 2 neurons, linear activation

7. **Model Training**
   - Loss function: `MAE`
   - Optimizer: `Adam`
   - Epochs: `200`
   - Batch size: `64`

8. **Evaluation and Visualization**
   - Evaluate model performance on the test set
   - Calculate R² scores for both targets
   - Plot observed vs predicted values for training and testing sets

9. **GUI Prediction Tool**
   - Build a simple Tkinter interface
   - Allow users to input temperature and oxygen values
   - Display predicted NORTHERN and SOUTHERN values

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Keras / TensorFlow
- Matplotlib
- Tkinter



## Author
- Yen-Chia Chiu
- Bachelor ’s Student in Oceanography with Micro-Program of Data Science
- National Sun Yat-sen University
