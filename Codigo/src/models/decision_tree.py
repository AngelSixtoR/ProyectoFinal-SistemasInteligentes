"""Árbol de decisión para estimar la tasa de ocupación municipal."""
from sklearn.tree import DecisionTreeRegressor


def build_model(max_depth: int = 4, min_samples_leaf: int = 10) -> DecisionTreeRegressor:
    return DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
    )
