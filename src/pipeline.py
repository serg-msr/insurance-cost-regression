import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

def build_pipeline(X, model=None):
    """Build a pipeline using predefined preprocessor(`StandardScaler` for numerical features,
                                                      `OneHotEncoder` for categorical features) with given model (default: LinearRegression).

    Args:
        X: pd.DataFrame
        model: BaseEstimator | None

    Returns:
        pipeline: preprocessor + model
    """

    if model is None:
        model = LinearRegression()


    numerical_features = X.select_dtypes(include=np.number).columns.to_list()
    categorical_features = X.select_dtypes(include="str").columns.to_list()

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(drop="first"), categorical_features)
    ])


    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])
