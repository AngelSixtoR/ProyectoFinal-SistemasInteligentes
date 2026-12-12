"""Random Forest para estimar la tasa de ocupación municipal."""
from sklearn.ensemble import RandomForestRegressor


def build_model(n_estimators: int = 300, max_depth: int | None = None) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )
