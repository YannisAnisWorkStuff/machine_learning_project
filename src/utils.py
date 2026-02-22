# helpers, seed, logging
import pandas as pd
import numpy as np
import warnings
from scipy.stats import skew
from sklearn.base import BaseEstimator, TransformerMixin


class MissingnessIndicator(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.4):
        self.threshold = threshold
        self.features_to_flag = []

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        missing_pct = X_df.isnull().mean()
        self.features_to_flag = missing_pct[missing_pct > self.threshold].index.tolist()
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        for col in self.features_to_flag:
            if col in X_df.columns:
                X_df[f'{col}_missing'] = X_df[col].isnull().astype(int)
        return X_df


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()

        # Respiratory function
        X_df['PF_ratio'] = X_df['PaO2_last'] / (X_df['FiO2_last'] + 1e-5)

        # Shock Index
        X_df['Shock_Index'] = X_df['HR_last'] / (X_df['MAP_last'] + 1e-5)

        # BMI
        X_df['BMI'] = X_df['Weight'] / ((X_df['Height']/100)**2)

        # Kidney function
        X_df['BUN_Creatinine_ratio'] = X_df['BUN_last'] / (X_df['Creatinine_last'] + 1e-5)

        return X_df


class SkewnessTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=1.0):
        self.threshold = threshold
        self.skewed_features = []

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        skewness = X_df.apply(lambda col: skew(col.dropna()))
        self.skewed_features = skewness[abs(skewness) > self.threshold].index.tolist()
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        for col in self.skewed_features:
            if col in X_df.columns:
                min_val = X_df[col].min()
                if min_val <= 0:
                    X_df[col] = np.log1p(X_df[col] - min_val + 1)
                else:
                    X_df[col] = np.log1p(X_df[col])
        return X_df


class OutlierCapper(BaseEstimator, TransformerMixin):
    def __init__(self, lower_percentile=1, upper_percentile=99):
        self.lower_percentile = lower_percentile
        self.upper_percentile = upper_percentile
        self.caps = {}

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X
        for col in X_df.select_dtypes(include=[np.number]).columns:
            self.caps[col] = {
                'lower': X_df[col].quantile(self.lower_percentile / 100),
                'upper': X_df[col].quantile(self.upper_percentile / 100)
            }
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
        for col in X_df.select_dtypes(include=[np.number]).columns:
            if col in self.caps:
                X_df[col] = X_df[col].clip(
                    lower=self.caps[col]['lower'],
                    upper=self.caps[col]['upper']
                )
        return X_df

