import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import(
accuracy_score,
precision_score,
recall_score,
f1_score,
confusion_matrix,
classification_report,
roc_curve,
roc_auc_score
)
data=load_breast_cancer()
df=pd.DataFrame(
    data.data,
    columns=data.feature_names
)
df["Target"]=data.target
print("\n====== DATASET INFORMATION ======")
print("\nFirst Five Records:")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nDataset Information:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nClass Distribution:")
print(df["Target"].value_counts())
print("\nTarget Names:", data.target_names)
X=df.drop("Target",axis=1)
y=df["Target"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
print("\nTraining Data Shape:",X_train.shape)
print("\nTesting Data Shape:",X_test.shape)
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.fit_transform(X_test)
model=SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale",
    probability=True,
    random_state=42
)
model.fit(X_train_scaled,y_train)
print("\nModel Training Completed")
y_pred=model.predict(X_test_scaled)
y_probability=model.predict_proba(X_test_scaled)[:,1]
accuracy=accuracy_score(y_test,y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc=roc_auc_score(y_test,y_probability)
print("\n========== MODEL PERFORMANCE ==========")
print("Accuracy:",round(accuracy * 100, 2), "%")
print("Precision:",round(precision,4))
print("Recall:",round(recall,4))
print("F1 Score:",round(f1,4))
print("ROC-AUC Score:",round(roc_auc,4))
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=data.target_names))
cm=confusion_matrix(y_test,y_pred)
plt.figure(figsize=(7,5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=data.target_names,
    yticklabels=data.target_names
)
plt.title("SVM - Confusion Matrix")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")
plt.tight_layout()
plt.show()

fpr,tpr,thresholds=roc_curve(
    y_test,
    y_probability
)
plt.figure(figsize=(7,5))
plt.plot(
    fpr,
    tpr,
    label=f"ROC CURVE(AUC={roc_auc:.2f})"
)
plt.plot(
    [0,1],
    [0,1],
    linestyle="--"
)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("SVM-ROC Curve")
plt.legend()
plt.tight_layout()
plt.show()
plt.figure(figsize=(7,5))
correlation=df.corr(numeric_only=True)["Target"].drop("Target")
correlation=correlation.abs().sort_values(ascending=False)
sns.barplot(
    x=correlation.head(10).values,
    y=correlation.head(10).index  
)
plt.title("Top 10 Features by Absolute Target Correlation")
plt.xlabel("Absolute Correlation")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

sample=X_test.iloc[[0]]
sample_scaled=scaler.transform(sample)
prediction=model.predict(sample_scaled)
predicted_class=data.target_names[prediction[0]]
print("\n========== SAMPLE PREDICTION ==========")
print("Predicted Class:", predicted_class)
print("\nActual Class:",data.target_names[y_test.iloc[0]])
print("\nStatistical Description:")
print(df.describe())
