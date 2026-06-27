# Titanic Survival Prediction

A supervised machine learning project that predicts whether a Titanic passenger survived or not, based on features like age, gender, ticket class and fare.

## Problem Statement

The sinking of the Titanic is one of the most well known disasters in history. Out of the passengers on board, some survived and some did not. The objective of this project is to build a supervised machine learning model that can predict whether a passenger would have survived or not, based on information such as their age, gender, ticket class, fare paid and the number of family members travelling with them. This is a binary classification problem, since the output can only have two values: Survived (1) or Not Survived (0).

## Dataset

The dataset used is the well known Titanic dataset, originally made available on the Kaggle competition **"Titanic - Machine Learning from Disaster"**.

- Dataset link: https://www.kaggle.com/c/titanic/data
- File: `data/train.csv`
- Rows: 891 | Columns: 12

| Column | Description |
|---|---|
| Survived | Target column. 0 = Did not survive, 1 = Survived |
| Pclass | Ticket class (1 = First, 2 = Second, 3 = Third) |
| Sex | Gender of the passenger |
| Age | Age of the passenger in years |
| SibSp | Number of siblings/spouses aboard |
| Parch | Number of parents/children aboard |
| Fare | Ticket fare paid |
| Embarked | Port of embarkation (C, Q or S) |

## Data Preprocessing

- Filled missing **Age** values with the median age.
- Filled missing **Embarked** values with the mode.
- Dropped **Cabin** (too many missing values), and **PassengerId**, **Name**, **Ticket** (not useful for prediction).
- Checked and handled duplicate rows.
- Label-encoded **Sex** and **Embarked** into numbers.
- Scaled features using **StandardScaler**.
- Split data into 80% training and 20% testing sets.

## Exploratory Data Analysis

All EDA charts are saved in the `results/` folder:

- `survival_count.png` – overall survival count
- `survival_by_gender.png` – survival split by gender
- `survival_by_class.png` – survival split by passenger class
- `age_distribution.png` – distribution of passenger ages
- `correlation_heatmap.png` – correlation between numeric features

**Key insight:** Female passengers and 1st class passengers had a much higher survival rate than male passengers and 3rd class passengers.

## Model Used

**Logistic Regression** was used since this is a binary classification problem and the dataset is small with a limited number of features.

## Training Process

1. Split cleaned data into features (X) and target (y).
2. Train-test split (80/20, `random_state=42`).
3. Scaled features using `StandardScaler`.
4. Trained `LogisticRegression` on the scaled training data.
5. Predicted on the test set using `model.predict()`.

## Results

| Metric | Score |
|---|---|
| Accuracy | 0.80 |
| Precision | 0.78 |
| Recall | 0.73 |
| F1-Score | 0.76 |

Confusion matrix and full metrics are saved in `results/confusion_matrix.png` and `results/metrics.txt`.

## Conclusion

The Logistic Regression model achieved an accuracy of about 80% on the test set. Gender and passenger class turned out to be the strongest indicators of survival, which matches the historical fact that women, children and first class passengers were given priority during the evacuation.

## Repository Structure

```
├── data/
│   └── train.csv
├── model/
│   ├── logistic_regression_model.pkl
│   └── scaler.pkl
├── notebook/
│   └── Titanic_Survival_Prediction.ipynb
├── results/
│   ├── survival_count.png
│   ├── survival_by_gender.png
│   ├── survival_by_class.png
│   ├── age_distribution.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix.png
│   └── metrics.txt
└── README.md
```

## References

- Titanic Dataset, Kaggle – https://www.kaggle.com/c/titanic/data
- Scikit-learn Documentation – https://scikit-learn.org/stable/documentation.html
- Pandas Documentation – https://pandas.pydata.org/docs/
- Seaborn Documentation – https://seaborn.pydata.org/
