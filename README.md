# Titanic Survival Prediction using Machine Learning

A machine learning project that predicts whether a passenger survived
the Titanic disaster using **Logistic Regression**. The project
demonstrates a complete beginner-to-intermediate machine learning
workflow: loading data, preprocessing, splitting the dataset, training a
model, evaluating predictions, and saving the trained model for reuse.

## Project Overview

The application uses passenger information from a Titanic dataset to
learn patterns associated with survival. It is implemented in Python
with Pandas, NumPy, and Scikit-learn. The trained model is saved as a
`.pkl` file using Joblib.

### Key Features

-   Loads passenger data from a CSV file.
-   Removes selected non-feature columns (`Passengerid`, `zero`, and
    `name`) when present.
-   Handles missing values in `Age`, `Fare`, and `Embarked`.
-   Converts the `Embarked` categorical feature into numeric indicator
    columns using one-hot encoding.
-   Splits the data into training and testing sets.
-   Trains a Logistic Regression classifier.
-   Evaluates the model using accuracy and a confusion matrix.
-   Saves the trained model as `MarvellousTitanic.pkl`.

## Machine Learning Workflow

``` text
Titanic CSV Dataset
        |
        v
     Load Data
        |
        v
 Data Preprocessing
 (drop selected columns,
  fill missing values,
  encode Embarked)
        |
        v
 Train / Test Split
    (80% / 20%)
        |
        v
 Logistic Regression
    Model Training
        |
        v
 Model Evaluation
 (Accuracy + Confusion Matrix)
        |
        v
 Save Trained Model
 (MarvellousTitanic.pkl)
```

## Tech Stack

  Technology     Purpose
  -------------- -----------------------------------------------------
  Python         Core programming language
  Pandas         CSV loading and data manipulation
  NumPy          Numerical computing dependency
  Scikit-learn   Data splitting, Logistic Regression, and evaluation
  Joblib         Saving the trained model

## Project Structure

``` text
Titanic-Survival-Prediction/
│
├── TitainceLogistices5_PreserveModel.py
├── MarvellousTitanicDataset.csv   # Add the dataset file here
├── MarvellousTitanic.pkl          # Generated after a successful run
└── README.md
```

> The dataset CSV is not included with the uploaded Python script. Place
> the dataset in the project root and ensure its filename is
> `MarvellousTitanicDataset.csv`, or update the filename in the script.

## Dataset Requirements

The script expects a CSV file named `MarvellousTitanicDataset.csv` with
the following columns:

-   `Survived` --- target column (0 = did not survive, 1 = survived).
-   `Age` --- passenger age.
-   `Fare` --- passenger fare.
-   `Embarked` --- port of embarkation.
-   `Passengerid`, `zero`, and `name` --- removed by the preprocessing
    function if present.

The script also retains other columns that are not explicitly removed.
**All remaining input features must be numeric before model training.**
If your dataset contains other text-based categorical columns (for
example, a `Sex` column stored as strings), encode those columns before
fitting Logistic Regression.

## Installation

### 1. Clone the repository

``` bash
git clone https://github.com/<your-username>/<your-repository-name>.git
cd <your-repository-name>
```

Replace the placeholders with your GitHub username and repository name.

### 2. Create and activate a virtual environment (recommended)

**Windows (Command Prompt):**

``` bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

``` bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install pandas numpy scikit-learn joblib
```

To capture the installed packages in a requirements file:

``` bash
pip freeze > requirements.txt
```

## How to Run

1.  Place `MarvellousTitanicDataset.csv` in the project directory.
2.  Open a terminal in the project directory.
3.  Run:

``` bash
python TitainceLogistices5_PreserveModel.py
```

The script will print a preview of the dataset, preprocessing and
training status messages, the accuracy score, and the confusion matrix.
It will then save the trained model as:

``` text
MarvellousTitanic.pkl
```

## Model Evaluation

The project uses a **train-test split of 80% training data and 20%
testing data**, with `random_state=42` for reproducibility.

The evaluation reports:

-   **Accuracy:** the proportion of test predictions that are correct.
-   **Confusion matrix:** a summary of correct and incorrect predictions
    for each class.

The actual accuracy depends on the dataset and its contents. Run the
script to obtain the result for your copy of the dataset.

## Model Persistence

After training and evaluation, Joblib serializes the fitted Logistic
Regression model:

``` python
joblib.dump(model, "MarvellousTitanic.pkl")
```

This allows the trained model to be loaded later without retraining:

``` python
import joblib

model = joblib.load("MarvellousTitanic.pkl")
```

To make predictions with the loaded model, provide input data with
exactly the same feature columns and preprocessing used during training.

## Current Scope and Possible Improvements

This version focuses on a straightforward classification workflow.
Possible next steps include:

-   Encode all remaining categorical features consistently.
-   Use a Scikit-learn preprocessing pipeline so training and future
    predictions apply identical transformations.
-   Add precision, recall, F1-score, and a classification report.
-   Compare Logistic Regression with other classification algorithms.
-   Add cross-validation and hyperparameter tuning.
-   Add exploratory data analysis and visualizations.
-   Build a simple interface or prediction API.

## Author

**Uday Balasaheb Jawale**

Machine Learning Project --- Titanic Survival Prediction

------------------------------------------------------------------------

## Important Note

This repository contains the model-training script. The Titanic CSV
dataset must be supplied separately. Do not commit private, restricted,
or unlicensed dataset files to a public repository; check the dataset's
usage terms before sharing it.
