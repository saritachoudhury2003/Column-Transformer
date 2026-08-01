# Column Transformer in Scikit-learn

## 📌 Project Overview

This project demonstrates how to use **ColumnTransformer** in Scikit-learn to apply different preprocessing techniques to different columns of a dataset. It combines multiple preprocessing steps into a single pipeline, making data preparation more organized and efficient.

---

## 📂 Dataset

This project uses a healthcare dataset containing the following features:

| Feature | Type |
|----------|------|
| age | Numerical |
| fever | Categorical |
| cough | Ordinal Categorical |
| gender | Categorical |
| city | Categorical |

---

## 🛠️ Libraries Used

- Pandas
- NumPy
- Scikit-learn

---

## 📖 Steps Performed

### 1. Import Required Libraries

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
```

---

### 2. Create a ColumnTransformer

```python
transformer = ColumnTransformer(
    transformers=[
        ('tnf1', SimpleImputer(), ['fever']),
        ('tnf2', OrdinalEncoder(categories=[['Mild', 'Strong']]), ['cough']),
        ('tnf3', OneHotEncoder(drop='first', sparse_output=False), ['gender', 'city'])
    ],
    remainder='passthrough'
)
```

---

### 3. Fit and Transform the Training Data

```python
x_train_transformed = transformer.fit_transform(x_train)
```

---

### 4. Transform the Test Data

```python
x_test_transformed = transformer.transform(x_test)
```

---

## ⚙️ Preprocessing Applied

### 1. Simple Imputer

Applied to the **fever** column.

- Replaces missing values.
- By default, fills missing categorical values with the most frequent category.

---

### 2. Ordinal Encoder

Applied to the **cough** column.

Encoding order:

| Category | Encoded Value |
|----------|---------------:|
| Mild | 0 |
| Strong | 1 |

Ordinal Encoding is suitable because the categories have a natural order.

---

### 3. One-Hot Encoder

Applied to:

- gender
- city

`drop='first'` removes the first category to prevent the **Dummy Variable Trap**.

Example:

| Gender | Male |
|---------|------|
| Female | 0 |
| Male | 1 |

---

### 4. Remainder

```python
remainder='passthrough'
```

This keeps all columns that are not explicitly transformed (such as **age**) unchanged.

---

## 📊 Output

The transformed dataset contains:

- Imputed values for missing data
- Ordinal encoded values
- One-hot encoded categorical features
- Numerical features passed through unchanged

All features are combined into a single NumPy array ready for machine learning.

---

## 🎯 Advantages of ColumnTransformer

- Applies different preprocessing techniques to different columns.
- Eliminates manual preprocessing for each feature.
- Prevents data leakage by fitting transformations only on the training data.
- Produces a clean preprocessing workflow.
- Easily integrates with Scikit-learn Pipelines.

---

## 💡 Key Concepts

- Data Preprocessing
- Feature Engineering
- Missing Value Imputation
- Ordinal Encoding
- One-Hot Encoding
- ColumnTransformer
- Machine Learning Pipeline

---

## 🚀 Conclusion

`ColumnTransformer` simplifies preprocessing by allowing multiple transformations to be applied to different columns in a single step. It improves code readability, reduces manual preprocessing, and creates a scalable workflow that integrates seamlessly with machine learning pipelines.
