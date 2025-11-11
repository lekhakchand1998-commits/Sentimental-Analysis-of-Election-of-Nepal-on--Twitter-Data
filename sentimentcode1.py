# ---------------COding of Traditional Machine Learning Models for Text Classification-------------------------

import os
import numpy as np
import pandas as pd
import re
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE

os.makedirs("results", exist_ok=True)

# --------------Load dataset--------------------
df = pd.read_excel("unique_tweets1.xlsx")

# --------------Preprocessing------------------------
def preprocess_dataset(df):
    df = df.dropna(subset=["label", "text"])
    df["label"] = df["label"].astype(int)
    df = df[df["label"] != 11]
    df = df[df["label"] !=3]
    df = df.drop_duplicates(subset=["text"])
    df = df.drop(columns=[col for col in df.columns if "Unnamed" in col], errors="ignore")

    nepali_stopwords = set([
        "मा", "को", "ले", "लाई", "भएको", "र", "छ", "छन्", "हो", "था",
        "गरेको", "एक", "थियो", "भए", "गर्छ", "गरे", "तर", "भनी", "गरेका", "कि"
    ])

    def clean_text(text):
        text = str(text)
        text = re.sub(r"http\S+|@\w+|#\w+|[^\w\s]|\d+", "", text.lower())
        return " ".join([w for w in text.split() if w not in nepali_stopwords])

    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"].str.strip() != ""]
    return df

df = preprocess_dataset(df)

# ---------------Feature Extraction (TF-IDF)---------------------------
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_tfidf = tfidf.fit_transform(df["clean_text"])
y = df["label"]

# -------------------Resampling with SMOTE----------------
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_tfidf, y)

# -------------------Train-Test Split-----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, stratify=y_resampled, random_state=42
)

def evaluate_model(model, name, X_test, y_test, y_pred):
    # Ensure positional indexing
    y_test = np.asarray(y_test).ravel()
    y_pred = np.asarray(y_pred).ravel()

    print(f"\n--- {name} Report ---")
    report_dict = classification_report(y_test, y_pred, digits=4, output_dict=True)
    print(classification_report(y_test, y_pred, digits=4))
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")

    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(f"results/{name.replace(' ', '_')}_classification_report.csv")

    # ----------------Confusion Matrix-----------------------
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"results/{name.replace(' ', '_')}_confusion_matrix.png", dpi=300)
    plt.show()
    plt.close()

    print(f"\nSome misclassified samples in {name}:")
    misclassified_idx = np.flatnonzero(y_test != y_pred)[:5]
    for i in misclassified_idx:
        print(f"True: {y_test[i]}, Pred: {y_pred[i]}")

# ----------------Logistic Regression----------------------
lr_params = {'C': [0.1, 1, 10], 'solver': ['liblinear']}
lr_grid = GridSearchCV(LogisticRegression(max_iter=1000), lr_params, cv=3, scoring='f1_macro', n_jobs=-1)
lr_grid.fit(X_train, y_train)
print(f"Best Logistic Regression Params: {lr_grid.best_params_}")
y_pred_lr = lr_grid.predict(X_test)
evaluate_model(lr_grid, "Logistic Regression", X_test, y_test, y_pred_lr)

# ---------------Random Forest------------------------
rf_params = {'n_estimators': [100, 200], 'max_depth': [None, 10, 20]}
rf_grid = GridSearchCV(RandomForestClassifier(), rf_params, cv=3, scoring='f1_macro', n_jobs=-1)
rf_grid.fit(X_train, y_train)
print(f"Best Random Forest Params: {rf_grid.best_params_}")
y_pred_rf = rf_grid.predict(X_test)
evaluate_model(rf_grid, "Random Forest", X_test, y_test, y_pred_rf)

# -------------------------------
# Linear SVM
# -------------------------------
svm_params = {'C': [0.1, 1, 10]}
if X_train.shape[0] > 10000:
    X_sub, _, y_sub, _ = train_test_split(
        X_train, y_train, train_size=10000, stratify=y_train, random_state=42
    )
else:
    X_sub, y_sub = X_train, y_train

svm_grid = GridSearchCV(LinearSVC(max_iter=2000), svm_params, cv=3, scoring='f1_macro', n_jobs=-1)
svm_grid.fit(X_sub, y_sub)
print(f"Best SVM Params: {svm_grid.best_params_}")

final_svm = LinearSVC(C=svm_grid.best_params_['C'], max_iter=2000)
final_svm.fit(X_train, y_train)
y_pred_svm = final_svm.predict(X_test)
evaluate_model(final_svm, "Linear SVM", X_test, y_test, y_pred_svm)
