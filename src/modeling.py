"""Build unfitted pipelines for the notebook comparisons and final training."""

from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.pipeline import make_pipeline as chain_pipeline
from sklearn.preprocessing import PowerTransformer

from .features import build_selected_features
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, QuantileTransformer, RobustScaler, StandardScaler)
import numpy as np


def make_numeric_scaler(name: str, seed: int) -> TransformerMixin:
    """Return the requested numeric transformer before fitting it to the training rows."""
    if name == "RobustScaler":
        return RobustScaler(quantile_range=(25.0, 75.0))
    if name == "PowerTransformer":
        # Yeo-Johnson can reduce skew even when values include zeros or negatives.
        return PowerTransformer(method="yeo-johnson", standardize=True)
    if name == "QuantileTransformer":
        return QuantileTransformer(
            n_quantiles=500,
            output_distribution="normal",
            random_state=seed,
        )
    if name == "Arcsinh + StandardScaler":
        return Pipeline(
            [
                ("arcsinh", FunctionTransformer(np.arcsinh)),
                ("standard_scaler", StandardScaler()),
            ]
        )
    if name == "StandardScaler":
        return StandardScaler()
    raise ValueError(f"Unknown numeric scaler: {name}")


def make_pipeline(
    numeric_columns: list[str],
    categorical_columns: list[str],
    min_frequency: int,
    estimator: BaseEstimator,
    *,
    numeric_scaler: str,
    seed: int,
    dense_one_hot: bool = True,
) -> Pipeline:
    """Build an unfitted pipeline for the engineered features.

    We fill numeric gaps with medians before scaling. For categorical fields,
    we use the most frequent training value before one-hot encoding.
    """
    transformers = []
    if numeric_columns:
        numeric_transformer = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", make_numeric_scaler(numeric_scaler, seed)),
            ]
        )
        transformers.append(
            ("num", numeric_transformer, numeric_columns)
        )
    if categorical_columns:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            # Pool rare categories. Unseen values get zeros for this field.
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=min_frequency,
                                sparse_output=not dense_one_hot,
                            ),
                        ),
                    ]
                ),
                categorical_columns,
            )
        )
    if not transformers:
        raise ValueError("No numeric or categorical predictors were found.")

    return Pipeline(
        [
            ("preprocessor", ColumnTransformer(transformers=transformers)),
            ("model", estimator),
        ]
    )


def make_model(task, name, config):
    """Return an unfitted classifier or regressor for the numeric feature sets."""
    settings = config["modeling"]
    classes = {
        "Classification": {
            "Random Forest": RandomForestClassifier,
            "Logistic Regression": LogisticRegression,
            "Extra Trees": ExtraTreesClassifier,
            "Gradient Boosting": GradientBoostingClassifier,
            "Histogram Gradient Boosting": HistGradientBoostingClassifier,
        },
        "Regression": {
            "Random Forest": RandomForestRegressor,
            "Extra Trees": ExtraTreesRegressor,
            "Gradient Boosting": GradientBoostingRegressor,
            "Histogram Gradient Boosting": HistGradientBoostingRegressor,
        },
    }
    estimator = classes[task][name](random_state=config["seed"], **settings["parameters"].get(name, {}))
    steps = []
    # Histogram Gradient Boosting handles missing values directly.
    if name != "Histogram Gradient Boosting":
        # Keep track of missing values such as recency on a first purchase.
        steps.append(("imputer", SimpleImputer(strategy="median", add_indicator=True)))
    if name == "Logistic Regression":
        steps.append(("scaler", PowerTransformer(method="yeo-johnson")))
    return Pipeline([*steps, ("model", estimator)])


def build_selected_model(purchases, task, config):
    """Return the purchase features and unfitted pipeline selected for this task.

    The classifier uses both numeric and categorical fields. The spending
    model uses the same numeric pipeline we tested in the notebook.
    """
    choice = config["modeling"]["selected"][task]
    inputs = build_selected_features(purchases, task, config)
    if choice["features"] == "All engineered":
        if task != "Classification" or choice["model"] != "Logistic Regression":
            raise ValueError("The engineered selection is configured for Logistic Regression.")
        numeric = inputs.select_dtypes(include="number").columns.tolist()
        categorical = [column for column in inputs if column not in numeric]
        model = make_pipeline(
            numeric,
            categorical,
            choice["one_hot_min_frequency"],
            LogisticRegression(random_state=config["seed"],
                               **config["modeling"]["parameters"].get(choice["model"], {})),
            numeric_scaler=choice["scaler"],
            seed=config["seed"],
        )
    else:
        model = make_model(task, choice["model"], config)
    # The selected settings take precedence over the model defaults.
    return inputs, model.set_params(**choice["parameters"])


def make_categorical_pipeline(estimator, numeric_features, categorical_features):
    """Build an unfitted pipeline for the categorical comparison.

    All variants use the same unscaled numeric inputs and missing indicators.
    The notebook marks missing categories before we encode them.
    """
    transformers = [("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric_features)]
    if categorical_features:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features))
    return chain_pipeline(ColumnTransformer(transformers, sparse_threshold=0), estimator)
