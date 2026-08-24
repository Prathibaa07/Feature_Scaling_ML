# Feature Scaling

## Overview

This project demonstrates **Feature Scaling** using Python and Scikit-learn on the Churn Modelling dataset. Feature scaling is used to bring numerical features into a common range so that differences in feature magnitude do not negatively affect data analysis and machine learning models.

## Objective

The main objectives of this notebook are:

* Load and explore the Churn Modelling dataset.
* Analyze numerical features using descriptive statistics.
* Select the **Age** and **Tenure** features.
* Check and handle missing values in the Age column.
* Apply **Min-Max Scaling** to normalize the selected features.
* Apply **Standard Scaling** to a sample numerical array.

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

## Feature Scaling Techniques

### 1. Min-Max Scaling

`MinMaxScaler` is used to transform the selected features into a normalized range.

```python
scaler = MinMaxScaler()
normalized_df = scaler.fit_transform(new_df)
```

### 2. Standard Scaling

`StandardScaler` is used to standardize values based on their mean and standard deviation.

```python
scaler = StandardScaler()
normalized_arr_ss = scaler.fit_transform(x_array)
```

## Data Processing

The notebook selects the **Age** and **Tenure** columns and checks for missing values. Missing values in the Age column are replaced with the mean Age:

```python
new_df['Age'] = new_df['Age'].fillna(new_df['Age'].mean())
```

After preprocessing, Min-Max Scaling and Standard Scaling are applied to demonstrate different approaches to feature scaling.

## Result

The notebook successfully demonstrates how numerical features can be transformed using **Min-Max Scaling** and **Standard Scaling**, making the data more suitable for further machine learning and analysis.
