def add_features(X):
    """ Add features(obese_smoker, smoker_bmi, age_squared) to an indicated DataFrame.

    Args:
        X: pd.DataFrame

    Returns:
        pd.DataFrame: with additional feature columns
    """


    X = X.copy()
    X["obese_smoker"] = ((X["smoker"] == "yes") & (X["bmi"] >= 30)).astype(int)
    X["smoker_bmi"] = (X["smoker"] == "yes") * X["bmi"]
    X["age2"] = X["age"] ** 2

    return X