import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

df = pd.read_csv("data/clean.csv")
X_train, X_test, y_train, y_test = train_test_split(
    df["content"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

# validation set for choosing the model, so the test set stays unseen
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

def make(clf):
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.7, max_features=50000)),
        ("clf", clf),
    ])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "SVM": CalibratedClassifierCV(LinearSVC()),   # calibration gives confidence scores
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
}

results = []
for name, clf in models.items():
    print("Training", name)
    pred = make(clf).fit(X_fit, y_fit).predict(X_val)
    results.append({"model": name,
                    "accuracy": accuracy_score(y_val, pred),
                    "f1": f1_score(y_val, pred, average="macro")})

table = pd.DataFrame(results).sort_values("f1", ascending=False)
print(table.to_string(index=False))
table.to_csv("model_comparison.csv", index=False)

best = table.iloc[0]["model"]
final = make(models[best]).fit(X_train, y_train)
print("\nBest model:", best)
print(classification_report(y_test, final.predict(X_test), target_names=["Fake", "Real"]))
joblib.dump(final, "model.joblib")