"""The baseline model: an SVR on count-based Morgan fingerprints."""

from __future__ import annotations

import numpy as np
from sklearn.svm import SVR


def fit_predict(x_train, y_train, x_test, c=10.0) -> np.ndarray:
    """Train an RBF support vector regressor and predict on the test features.

    Fingerprint + SVR is the kind of simple baseline that often matches a graph
    neural network on small molecular property datasets.
    """
    model = SVR(kernel="rbf", C=c, gamma="scale")
    model.fit(np.asarray(x_train), np.asarray(y_train))
    return model.predict(np.asarray(x_test))
