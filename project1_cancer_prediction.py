"""
Project 1: Breast Cancer Prediction using Machine Learning
Compares two models, prints a report and saves charts.

Run:
    pip install scikit-learn pandas matplotlib
    python project1_cancer_prediction.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

best_name, best_model, best_score = None, None, 0.0
for name, model in models.items():
    cv = cross_val_score(model, X_train, y_train, cv=5).mean()
    model.fit(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print(f"{name}: CV accuracy = {cv:.3f} | Test accuracy = {test_acc:.3f}")
    if test_acc > best_score:
        best_name, best_model, best_score = name, model, test_acc

print(f"\nBest model: {best_name}\n")
preds = best_model.predict(X_test)
print(classification_report(y_test, preds, target_names=data.target_names))

ConfusionMatrixDisplay.from_predictions(
    y_test, preds, display_labels=data.target_names
)
plt.title(f"Confusion matrix - {best_name}")
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

if best_name == "Random Forest":
    importances = (
        pd.Series(best_model.feature_importances_, index=X.columns)
        .sort_values()
        .tail(10)
    )
    importances.plot(kind="barh", title="Top 10 important features")
    plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

print("Saved: confusion_matrix.png (and feature_importance.png if Random Forest won)")
