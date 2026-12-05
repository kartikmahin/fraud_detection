"""
Preprocessing Module for Fraud Detection
Handles scaling, transformation, and final preprocessing steps
"""

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
import numpy as np


class Preprocessor:
    """
    Preprocessing pipeline for fraud detection models
    """
    
    def __init__(self, scaler_type='robust'):
        self.scaler_type = scaler_type
        self.scaler = None
        self.imputer = None
        
    def get_scaler(self):
        """
        Get appropriate scaler based on type
        """
        if self.scaler_type == 'standard':
            return StandardScaler()
        elif self.scaler_type == 'minmax':
            return MinMaxScaler()
        elif self.scaler_type == 'robust':
            return RobustScaler()
        else:
            return StandardScaler()
    
    def fit_transform(self, X_train, X_test=None):
        """
        Fit scaler on training data and transform both train and test
        """
        self.scaler = self.get_scaler()
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def transform(self, X):
        """
        Transform data using fitted scaler
        """
        if self.scaler is None:
            raise ValueError("Scaler not fitted. Call fit_transform first.")
        
        return self.scaler.transform(X)
    
    def handle_imbalance_smote(self, X_train, y_train, random_state=42):
        """
        Apply SMOTE (Synthetic Minority Over-sampling Technique)
        
        SMOTE creates synthetic samples of the minority class by:
        1. Selecting a minority class sample randomly
        2. Finding its k nearest neighbors (default k=5)
        3. Randomly selecting one of the k neighbors
        4. Generating a new sample along the line between the two
        
        This helps the model learn better decision boundaries for
        the minority class without simply duplicating existing samples.
        """
        try:
            from imblearn.over_sampling import SMOTE
        except ImportError:
            print("imbalanced-learn not installed. Install with: pip install imbalanced-learn")
            return X_train, y_train
        
        print("\n--- Applying SMOTE ---")
        print(f"Before SMOTE:")
        print(f"  Class 0 (Legitimate): {sum(y_train == 0)}")
        print(f"  Class 1 (Fraud): {sum(y_train == 1)}")
        
        smote = SMOTE(random_state=random_state)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        
        print(f"\nAfter SMOTE:")
        print(f"  Class 0 (Legitimate): {sum(y_resampled == 0)}")
        print(f"  Class 1 (Fraud): {sum(y_resampled == 1)}")
        
        return X_resampled, y_resampled
    
    def handle_imbalance_undersampling(self, X_train, y_train, random_state=42):
        """
        Apply Random Under Sampling
        
        Randomly removes samples from the majority class to match
        the minority class count. Simple but loses information.
        
        Pros:
        - Simple to implement
        - Reduces training time
        
        Cons:
        - Loses valuable information from majority class
        - May create biased sample if random selection is unlucky
        """
        from imblearn.under_sampling import RandomUnderSampler
        
        print("\n--- Applying Random Under Sampling ---")
        print(f"Before Under Sampling:")
        print(f"  Class 0 (Legitimate): {sum(y_train == 0)}")
        print(f"  Class 1 (Fraud): {sum(y_train == 1)}")
        
        rus = RandomUnderSampler(random_state=random_state)
        X_resampled, y_resampled = rus.fit_resample(X_train, y_train)
        
        print(f"\nAfter Under Sampling:")
        print(f"  Class 0 (Legitimate): {sum(y_resampled == 0)}")
        print(f"  Class 1 (Fraud): {sum(y_resampled == 1)}")
        
        return X_resampled, y_resampled
    
    def handle_imbalance_smoteenn(self, X_train, y_train, random_state=42):
        """
        Apply SMOTE + ENN (Edited Nearest Neighbors)
        
        Combines oversampling with cleaning:
        - SMOTE creates synthetic minority samples
        - ENN removes samples that are misclassified by NN
        
        This results in a cleaner, more distinct decision boundary
        """
        from imblearn.combine import SMOTEENN
        
        print("\n--- Applying SMOTE + ENN ---")
        print(f"Before SMOTEENN:")
        print(f"  Class 0 (Legitimate): {sum(y_train == 0)}")
        print(f"  Class 1 (Fraud): {sum(y_train == 1)}")
        
        smoteenn = SMOTEENN(random_state=random_state)
        X_resampled, y_resampled = smoteenn.fit_resample(X_train, y_train)
        
        print(f"\nAfter SMOTEENN:")
        print(f"  Class 0 (Legitimate): {sum(y_resampled == 0)}")
        print(f"  Class 1 (Fraud): {sum(y_resampled == 1)}")
        
        return X_resampled, y_resampled


class CostSensitiveLearning:
    """
    Cost-sensitive learning to handle class imbalance
    
    Instead of changing the data distribution, we modify the
    learning algorithm to penalize misclassification differently
    for each class.
    
    In fraud detection:
    - False Negative (missed fraud): HIGH cost (financial loss)
    - False Positive (blocked legitimate): LOW cost (customer inconvenience)
    
    We assign higher weight to minority class to make the model
    more sensitive to detecting fraud.
    """
    
    def __init__(self):
        pass
    
    def compute_class_weights(self, y_train):
        """
        Compute balanced class weights
        
        Weight = n_samples / (n_classes * n_samples_for_class)
        
        This gives higher weight to the minority class
        """
        from sklearn.utils.class_weight import compute_class_weight
        
        classes = np.unique(y_train)
        weights = compute_class_weight('balanced', classes=classes, y=y_train)
        
        class_weights = dict(zip(classes, weights))
        
        print("\n--- Class Weights ---")
        for cls, weight in class_weights.items():
            label = "Legitimate" if cls == 0 else "Fraud"
            print(f"  Class {cls} ({label}): {weight:.4f}")
        
        return class_weights
    
    def get_sample_weights(self, y_train, class_weights=None):
        """
        Generate sample weights for training
        """
        if class_weights is None:
            class_weights = self.compute_class_weights(y_train)
        
        sample_weights = np.array([class_weights[y] for y in y_train])
        
        return sample_weights


def compare_sampling_methods(X_train, y_train):
    """
    Compare different sampling methods
    
    This helps understand which approach works best for the dataset
    """
    preprocessor = Preprocessor()
    
    results = {
        'Original': len(y_train),
    }
    
    try:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=42)
        X_res, y_res = smote.fit_resample(X_train, y_train)
        results['SMOTE'] = len(y_res)
    except:
        pass
    
    try:
        from imblearn.under_sampling import RandomUnderSampler
        rus = RandomUnderSampler(random_state=42)
        X_res, y_res = rus.fit_resample(X_train, y_train)
        results['Under Sampling'] = len(y_res)
    except:
        pass
    
    print("\n--- Sampling Method Comparison ---")
    for method, count in results.items():
        print(f"{method}: {count} samples")
    
    return results


# ============================================================================
# Unified, leak-free ML pipeline (LightGBM + optional SMOTE + calibration)
# ============================================================================
#
# The classes above are retained for backwards compatibility with the legacy
# PyTorch training path and the existing tests. The helpers below implement the
# recommended production pipeline:
#
#   raw DataFrame
#     -> ColumnTransformer (median / most-frequent imputation,
#                           OneHotEncoder(handle_unknown="ignore"),
#                           StandardScaler)
#     -> optional SMOTE (imblearn, fitted only inside training folds)
#     -> LightGBM(class_weight="balanced")
#     -> CalibratedClassifierCV (sigmoid)
#
# The split happens *before* any fitting, and the whole object is persisted as
# a single joblib artifact so inference and training never drift apart.
# ----------------------------------------------------------------------------

import joblib
import pandas as pd
from pathlib import Path

ID_COLUMNS = ("transaction_id", "customer_id")
TARGET_COLUMN = "is_fraud"
NON_FEATURE_COLUMNS = ("fraud_type",)


def get_feature_columns(df):
    """Split a raw dataframe into numeric and categorical feature names.

    Identifier columns, the target and informational-only columns are excluded.
    """
    drop = set(ID_COLUMNS) | {TARGET_COLUMN} | set(NON_FEATURE_COLUMNS)
    feature_cols = [c for c in df.columns if c not in drop]
    categorical = [
        c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])
    ]
    numeric = [c for c in feature_cols if c not in categorical]
    return numeric, categorical


def build_preprocessor(numeric_features, categorical_features, scaler="standard"):
    """Build the imputation + encoding + scaling ColumnTransformer."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline as SkPipeline
    from sklearn.preprocessing import (
        MinMaxScaler,
        OneHotEncoder,
        RobustScaler,
        StandardScaler,
    )

    scalers = {
        "standard": StandardScaler,
        "robust": RobustScaler,
        "minmax": MinMaxScaler,
    }
    scaler_obj = scalers.get(scaler, StandardScaler)()

    numeric_pipe = SkPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler_obj),
    ])
    categorical_pipe = SkPipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        [
            ("num", numeric_pipe, list(numeric_features)),
            ("cat", categorical_pipe, list(categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(
    numeric_features,
    categorical_features,
    *,
    use_smote=False,
    calibrate=True,
    cv=3,
    random_state=42,
    scaler="standard",
    lgbm_params=None,
):
    """Build a single leak-free pipeline object.

    Parameters
    ----------
    numeric_features, categorical_features : list[str]
        Column names produced by :func:`get_feature_columns`.
    use_smote : bool
        Insert SMOTE between preprocessing and the classifier. SMOTE is fitted
        inside the pipeline (and inside each calibration fold), so it never
        sees validation/test rows.
    calibrate : bool
        Wrap the classifier in :class:`CalibratedClassifierCV`.
    cv : int
        Number of folds used for probability calibration.
    scaler : {"standard", "robust", "minmax"}
    lgbm_params : dict, optional
        Overrides for the LightGBM hyper-parameters.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import Pipeline as SkPipeline

    try:
        from imblearn.pipeline import Pipeline as ImbPipeline
    except ImportError:  # pragma: no cover - imblearn is a hard dependency
        ImbPipeline = SkPipeline

    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "LightGBM is required for the unified pipeline. "
            "Install it with: pip install lightgbm"
        ) from exc

    params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 20,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "class_weight": "balanced",
        "random_state": random_state,
        "n_jobs": -1,
        "verbosity": -1,
    }
    if lgbm_params:
        params.update(lgbm_params)

    steps = [
        (
            "prep",
            build_preprocessor(
                numeric_features, categorical_features, scaler=scaler
            ),
        )
    ]
    if use_smote:
        from imblearn.over_sampling import SMOTE

        steps.append(
            ("smote", SMOTE(random_state=random_state, k_neighbors=5))
        )
    steps.append(("clf", LGBMClassifier(**params)))

    base = ImbPipeline(steps) if use_smote else SkPipeline(steps)
    estimator = (
        CalibratedClassifierCV(estimator=base, method="sigmoid", cv=cv)
        if calibrate
        else base
    )

    return FraudPipeline(
        estimator=estimator,
        numeric_features=list(numeric_features),
        categorical_features=list(categorical_features),
        use_smote=use_smote,
        calibrated=calibrate,
        random_state=random_state,
    )


class FraudPipeline:
    """Thin wrapper around a fitted sklearn/imblearn pipeline.

    Provides a stable prediction interface plus helpers for SHAP explainability
    and persistence.
    """

    def __init__(
        self,
        estimator,
        numeric_features,
        categorical_features,
        use_smote=False,
        calibrated=True,
        random_state=42,
        threshold=0.5,
    ):
        self.estimator = estimator
        self.numeric_features = list(numeric_features)
        self.categorical_features = list(categorical_features)
        self.feature_columns = list(numeric_features) + list(categorical_features)
        self.use_smote = use_smote
        self.calibrated = calibrated
        self.random_state = random_state
        self.threshold = threshold
        self.n_features_in_ = len(self.feature_columns)

    # -- training / inference ------------------------------------------------
    def fit(self, X, y):
        self.estimator.fit(X, y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        proba = np.asarray(self.estimator.predict_proba(X))
        if proba.ndim == 2 and proba.shape[1] == 2:
            return proba[:, 1]
        return proba.ravel()

    def predict(self, X, threshold=None):
        thr = self.threshold if threshold is None else float(threshold)
        return (self.predict_proba(X) >= thr).astype(int)

    # -- introspection -------------------------------------------------------
    def _fitted_base(self):
        """Return the fitted (non-calibration) pipeline."""
        est = self.estimator
        calibrated_classifiers = getattr(est, "calibrated_classifiers_", None)
        if calibrated_classifiers:
            return calibrated_classifiers[0].estimator
        return est

    def get_preprocessor(self):
        return self._fitted_base().named_steps["prep"]

    def get_tree_model(self):
        """Return the underlying LightGBM classifier (for SHAP)."""
        return self._fitted_base().named_steps["clf"]

    def transform(self, X):
        """Apply the fitted preprocessor; returns (matrix, feature_names)."""
        pre = self.get_preprocessor()
        Xt = np.asarray(pre.transform(X))
        try:
            names = [str(n) for n in pre.get_feature_names_out()]
        except Exception:  # pragma: no cover - defensive
            names = [f"feature_{i}" for i in range(Xt.shape[1])]
        return Xt, names

    def feature_importances(self):
        """Return {feature_name: importance} for the underlying LightGBM."""
        model = self.get_tree_model()
        importances = getattr(model, "feature_importances_", None)
        if importances is None:
            return {}
        # Feature names come from the fitted preprocessor, not from data.
        try:
            names = [str(n) for n in self.get_preprocessor().get_feature_names_out()]
        except Exception:  # pragma: no cover
            names = [f"feature_{i}" for i in range(len(importances))]
        return dict(zip(names, importances.tolist()))

    # -- persistence ---------------------------------------------------------
    def save(self, path):
        path = Path(path) if not isinstance(path, Path) else path
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path):
        return joblib.load(path)


def load_pipeline(path="models/fraud_pipeline.joblib"):
    """Load a persisted :class:`FraudPipeline` (raises if missing)."""
    return joblib.load(path)


if __name__ == "__main__":
    from src.data_pipeline import main
    
    pipeline, X_train, X_test, y_train, y_test = main()
    
    preprocessor = Preprocessor(scaler_type='robust')
    X_train_scaled, X_test_scaled = preprocessor.fit_transform(X_train, X_test)
    
    print("\n--- Comparing Sampling Methods ---")
    compare_sampling_methods(X_train_scaled, y_train)
