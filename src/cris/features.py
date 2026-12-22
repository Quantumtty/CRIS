"""Feature preprocessing builders for CRIS (always fit inside Pipeline)."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
ALL_FEATURES = ["Time"] + PCA_FEATURES + ["Amount"]
NO_TIME_FEATURES = PCA_FEATURES + ["Amount"]


def get_feature_columns(include_time: bool = True) -> list[str]:
    return list(ALL_FEATURES) if include_time else list(NO_TIME_FEATURES)


def build_preprocessor(
    scale_amount_time: bool = True,
    include_time: bool = True,
) -> ColumnTransformer:
    """Build a ColumnTransformer that scales Amount (and Time if included).

    V1-V28 are anonymous PCA components and are passed through unchanged.
    """
    if scale_amount_time:
        scale_cols = ["Amount", "Time"] if include_time else ["Amount"]
        return ColumnTransformer(
            transformers=[
                ("scale", RobustScaler(), scale_cols),
                ("pca", "passthrough", PCA_FEATURES),
            ],
            remainder="drop",
        )
    pass_cols = get_feature_columns(include_time=include_time)
    return ColumnTransformer(
        transformers=[("pass", "passthrough", pass_cols)],
        remainder="drop",
    )
