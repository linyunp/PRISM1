from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def build_classifier(name: str):
    if name == "logistic_regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000, class_weight="balanced", random_state=0),
        )
    if name == "linear_svm":
        return make_pipeline(StandardScaler(), LinearSVC(class_weight="balanced", random_state=0))
    raise ValueError(f"Unsupported classifier: {name}")


def fit_predict(train_features, train_labels, test_features, classifier_name: str):
    clf = build_classifier(classifier_name)
    x_train = np.asarray(train_features, dtype=np.float32)
    y_train = np.asarray(train_labels, dtype=np.int64)
    x_test = np.asarray(test_features, dtype=np.float32)
    clf.fit(x_train, y_train)
    return clf, clf.predict(x_test)

