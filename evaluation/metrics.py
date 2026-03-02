import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


def rmse_score(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mae_score(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)


def precision_at_k(recommended_items, relevant_items, k=10):
    recommended_at_k = recommended_items[:k]
    relevant_set = set(relevant_items)

    hits = len(set(recommended_at_k) & relevant_set)
    return hits / k if k > 0 else 0