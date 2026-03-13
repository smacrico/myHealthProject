"""MSFlarePredictor

Clean, single-file implementation that provides the API used by the
tests and demo scripts. Uses scikit-learn RandomForestClassifier by
default with an optional XGBoost fallback when available.

Exported class:
 - MSFlarePredictor(config: Optional[dict])

Key methods:
 - prepare_features(df) -> (X, feature_names)
 - create_target_variable(df, params=None) -> pd.Series
 - train_models(X, y, model_list) -> summary dict
 - predict_flare_risk(X, model_name) -> (preds, probs)
"""

from typing import Tuple, List, Dict, Any, Optional, Union
import logging
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import NotFittedError
from pathlib import Path
import joblib

try:
    import xgboost as xgb  # optional
    _HAS_XGBOOST = True
except Exception:
    _HAS_XGBOOST = False


class MSFlarePredictor:
    """Predictor for MS flare risk.

    Args:
        config: optional dict with keys:
            - random_state: int (default 42)
            - rf_params: dict passed to RandomForestClassifier
            - cv_folds: int cross-validation folds (default 3)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.random_state = int(self.config.get("random_state", 42))
        self.rf_params = dict(self.config.get("rf_params", {}))
        self.cv_folds = int(self.config.get("cv_folds", 3))
        self.models: Dict[str, Any] = {}
        self.is_fitted = False

    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Return numeric feature matrix X and feature names.

        Drops typical non-feature columns (e.g. 'timestamp', 'flare_risk'),
        selects numeric dtypes, and imputes missing values with column mean.
        """
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")

        drop_cols = [c for c in ["timestamp", "flare_risk"] if c in df.columns]
        X = df.drop(columns=drop_cols, errors="ignore")
        X = X.select_dtypes(include=[np.number]).copy()
        if X.shape[1] == 0:
            # No numeric columns; return empty frame and empty list to let
            # callers handle this case explicitly.
            return X, []

        X = X.fillna(X.mean())
        return X, list(X.columns)

    def create_target_variable(self, df: pd.DataFrame, params: Optional[Dict[str, Any]] = None) -> pd.Series:
        """Return a binary target series for flare risk.

        If the dataframe already contains a 'flare_risk' column it is used.
        Otherwise a simple deterministic rule based on stress, energy,
        sleep, and HRV is applied (useful for demos/tests).
        """
        params = params or {}
        if "flare_risk" in df.columns:
            return df["flare_risk"].astype(int)

        score = pd.Series(0, index=df.index)
        if "stress_score" in df.columns:
            score += (df["stress_score"] > params.get("stress_threshold", 60)).astype(int)
        if "energy_level" in df.columns:
            score += (df["energy_level"] < params.get("energy_threshold", 4)).astype(int)
        if "sleep_quality" in df.columns:
            score += (df["sleep_quality"] < params.get("sleep_threshold", 5)).astype(int)
        if "hrv_rmssd" in df.columns:
            score += (df["hrv_rmssd"] < params.get("hrv_threshold", 25)).astype(int)

        # Small deterministic noise so datasets without signals still have
        # some positives. Controlled by random_state for reproducibility.
        rng = np.random.RandomState(self.random_state)
        noise = (rng.rand(len(df)) < params.get("random_flare_prob", 0.05)).astype(int)
        score = score + noise

        return (score > 0).astype(int)

    def _train_single(self, X: pd.DataFrame, y: pd.Series, model_name: str):
        if model_name == "random_forest":
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("rf", RandomForestClassifier(random_state=self.random_state, **self.rf_params)),
            ])
        elif model_name == "xgboost" and _HAS_XGBOOST:
            clf = Pipeline([
                ("scaler", StandardScaler()),
                ("xgb", xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=self.random_state)),
            ])
        else:
            raise ValueError(f"Unsupported or unavailable model: {model_name}")

        # Attempt cross-validation; if it fails (small dataset), return default
        try:
            cv_scores = cross_val_score(clf, X, y, cv=self.cv_folds, scoring="roc_auc")
            cv_mean = float(np.mean(cv_scores))
            cv_std = float(np.std(cv_scores))
        except Exception:
            cv_mean = 0.5
            cv_std = 0.0

        clf.fit(X, y)
        return clf, {"cv_mean": cv_mean, "cv_std": cv_std}

    def train_models(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_list: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Train models named in model_list and store them in self.models.

        If model_list is None, a sensible default set of models is used
        (always includes 'random_forest' and 'xgboost' if available).

        Returns a dict mapping model_name -> summary dict (cv_mean, cv_std).
        """
        # Choose default models when none provided
        if model_list is None:
            model_list = ["random_forest"]
            if _HAS_XGBOOST:
                model_list.append("xgboost")

        # If the target has fewer than two classes, skip training and return
        # a results dict containing errors per requested/default model to
        # avoid calling model libraries (XGBoost may abort on degenerate labels).
        if len(np.unique(y)) < 2:
            msg = "Insufficient variation in target variable (need at least two classes); training skipped"
            results = {m: {"error": msg} for m in model_list}
            return results

        results: Dict[str, Dict[str, Any]] = {}
        for model_name in model_list:
            clf, summary = self._train_single(X, y, model_name)
            self.models[model_name] = clf
            results[model_name] = summary

        self.is_fitted = True
        return results

    def predict_flare_risk(self, X: pd.DataFrame, model_name: str) -> Tuple[pd.Series, pd.Series]:
        """Predict using a trained model.

        Returns (predictions, probabilities_for_positive_class).
        Raises NotFittedError if the requested model is not trained.
        """
        if model_name not in self.models:
            raise NotFittedError(f"Model '{model_name}' is not trained")

        clf = self.models[model_name]
        X_proc = X.select_dtypes(include=[np.number]).copy()
        if X_proc.shape[1] == 0:
            # No numeric features; return empty series matching index
            empty_idx = X.index
            return pd.Series(index=empty_idx, dtype=int), pd.Series(0.0, index=empty_idx)

        X_proc = X_proc.fillna(X_proc.mean())
        preds = pd.Series(clf.predict(X_proc), index=X_proc.index)
        try:
            probs = pd.Series(clf.predict_proba(X_proc)[:, 1], index=X_proc.index)
        except Exception:
            probs = pd.Series(0.0, index=X_proc.index)

        return preds, probs

    def save_models(self, output_dir: Union[str, Path]):
        """Save trained models to the given directory using joblib.

        Each model is stored as `<model_name>.joblib`.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for name, model in self.models.items():
            try:
                joblib.dump(model, output_dir / f"{name}.joblib")
            except Exception as e:
                # Non-fatal: continue saving other models
                logging.getLogger(__name__).warning(f"Failed to save model {name}: {e}")

    def load_models(self, input_dir: Union[str, Path]):
        """Load joblib-saved models from a directory into self.models.

        Files named `<model_name>.joblib` are loaded and stored under `model_name`.
        """
        input_dir = Path(input_dir)
        if not input_dir.exists():
            raise FileNotFoundError(f"Models directory not found: {input_dir}")

        for file in input_dir.glob("*.joblib"):
            name = file.stem
            try:
                self.models[name] = joblib.load(file)
            except Exception as e:
                logging.getLogger(__name__).warning(f"Failed to load model {file}: {e}")

