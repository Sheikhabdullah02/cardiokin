"""Predict heart disease from the most similar patients (k-nearest neighbours).

k is chosen by cross-validation on the training patients only. The test patients are used once.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("heart.csv")
URL = "https://archive.ics.uci.edu/static/public/45/data.csv"
OUT = Path("results")


def load():
    if not DATA.exists():
        pd.read_csv(URL).to_csv(DATA, index=False)
    df = pd.read_csv(DATA).dropna()
    return df.drop(columns="num"), (df["num"] > 0).astype(int)


def main():
    X, y = load()
    assert len(X) == 297 and X.shape[1] == 13, "unexpected data"
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    search = GridSearchCV(
        make_pipeline(StandardScaler(), KNeighborsClassifier()),
        {"kneighborsclassifier__n_neighbors": list(range(1, 52, 2))},
        cv=folds, n_jobs=-1, return_train_score=True,
    ).fit(X_train, y_train)
    k = search.best_params_["kneighborsclassifier__n_neighbors"]
    guess = search.predict(X_test)
    unscaled = cross_val_score(KNeighborsClassifier(k), X_train, y_train, cv=folds).mean()
    result = {
        "patients": len(X),
        "test_patients": len(X_test),
        "k": k,
        "cv_accuracy": round(search.best_score_, 3),
        "cv_accuracy_without_scaling": round(unscaled, 3),
        "test_accuracy": round(accuracy_score(y_test, guess), 3),
        "test_sensitivity": round(recall_score(y_test, guess), 3),
        "test_specificity": round(recall_score(y_test, guess, pos_label=0), 3),
        "test_confusion_matrix": confusion_matrix(y_test, guess).tolist(),
        "always_guess_healthy_accuracy": round(DummyClassifier().fit(X_train, y_train).score(X_test, y_test), 3),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))

    ks = search.cv_results_["param_kneighborsclassifier__n_neighbors"].data.astype(int)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ks, search.cv_results_["mean_train_score"], color="#94a3b8", label="Patients it has seen")
    ax.plot(ks, search.cv_results_["mean_test_score"], color="#0e7490", label="Patients held back")
    ax.axvline(k, color="#0e7490", ls=":", lw=1)
    ax.set(xlabel="Similar patients compared (k)", ylabel="Accuracy", title=f"Accuracy on held-back patients peaks at k = {k}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "choosing-k.png", dpi=160)


if __name__ == "__main__":
    main()
