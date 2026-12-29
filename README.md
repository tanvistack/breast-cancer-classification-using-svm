# Breast Cancer Classification Using SVM

## Project Overview

This project focuses on classifying breast cancer tumors as Malignant or Benign using different medical features.

A **Support Vector Machine (SVM)** machine learning algorithm is used to perform binary classification and predict the tumor category based on the input features.

## Dataset

**Dataset:** Breast Cancer Wisconsin Dataset

- **Source:** Scikit-learn Built-in Dataset
- **Total Records:** 569
- **Input Features:** 30
- **Target Column:** `Target`
- **Problem Type:** Binary Classification

### Target Variable

- `0` – Malignant
- `1` – Benign

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Algorithm Used

### Support Vector Machine (SVM)

Support Vector Machine is a supervised machine learning algorithm used for classification and regression problems.

It finds an optimal hyperplane that separates different classes by maximizing the margin between them.

This project uses the **RBF (Radial Basis Function) kernel** to handle nonlinear classification.

## Project Workflow

1. Import required libraries.
2. Load the Breast Cancer dataset using Scikit-learn.
3. Explore the dataset.
4. Perform Exploratory Data Analysis (EDA).
5. Check missing values.
6. Separate independent and dependent variables.
7. Split the dataset into training and testing sets.
8. Apply feature scaling using StandardScaler.
9. Train the SVM classification model.
10. Make predictions.
11. Evaluate model performance.
12. Visualize the results.

## Model Evaluation

The following evaluation metrics are used:

- Accuracy Score
- Precision Score
- Recall Score
- F1-Score
- ROC-AUC Score
- Confusion Matrix
- Classification Report

## Visualizations

- Class Distribution
- Feature Correlation Graph
- Confusion Matrix
- ROC Curve

## Project Structure

```text
breast-cancer-classification-using-svm/
│
├── svm_classifier.py
├── requirements.txt
├── README.md
│
└── output/
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── feature_correlation.png
```

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone <your-repository-url>
```

### Step 2: Navigate to the Project Folder

```bash
cd breast-cancer-classification-using-svm
```

### Step 3: Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### Step 4: Run the Project

```bash
python svm_classifier.py
```

## Project Output

The project displays:

- Dataset analysis and information.
- Training and testing data details.
- SVM model predictions.
- Model evaluation metrics.
- Confusion matrix.
- ROC curve.
- Feature correlation visualization.

## Future Improvements

- Compare Linear, Polynomial and RBF kernels.
- Perform hyperparameter tuning using GridSearchCV.
- Apply K-Fold Cross Validation.
- Compare SVM with Logistic Regression and KNN.
- Improve model performance.
- Deploy the model using Flask or Streamlit.

## Learning Outcomes

- Understanding Support Vector Machine.
- Learning about hyperplanes, margins and support vectors.
- Understanding different SVM kernels.
- Applying feature scaling.
- Implementing binary classification.
- Evaluating machine learning models.

## Note

This project is developed for educational purposes and is not intended for clinical diagnosis.

## Author

**Tanvi**

BCA – Artificial Intelligence and Data Science

---

If you find this project interesting, consider giving the repository a ⭐.
