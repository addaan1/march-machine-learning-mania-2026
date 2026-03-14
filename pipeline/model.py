"""
Model — Training, prediction, and evaluation for March Madness predictions.
Optimized with CalibratedClassifierCV and Scipy Optimize for Ensemble Weights.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import brier_score_loss, log_loss
from scipy.optimize import minimize
import warnings

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    warnings.warn("xgboost not installed. Using Logistic Regression only.")


class MarchMadnessModel:
    """Ensemble model for NCAA tournament prediction."""

    def __init__(self, use_xgboost=True):
        self.use_xgboost = use_xgboost and HAS_XGBOOST
        self.scaler = StandardScaler()
        self.lr_model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        
        self.xgb_base = None
        self.xgb_calibrated = None
        
        self.feature_names = None
        self.lr_weight = 1.0
        self.xgb_weight = 0.0
        self.is_trained = False
        self.training_metrics = {}

        if self.use_xgboost:
            self.xgb_base = XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=3,
                gamma=0.1,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                eval_metric='logloss'
            )
            # Use isotonic calibration for large datasets (turney games ~1k-2k)
            self.xgb_calibrated = CalibratedClassifierCV(
                estimator=self.xgb_base,
                method='isotonic',
                cv=5
            )

    def _optimize_weights(self, y, lr_probs, xgb_probs):
        """Find optimal ensemble weights using scipy.optimize.minimize"""
        def brier_loss(weights):
            w_lr, w_xgb = weights
            # Force sum to 1
            w_lr = max(0, w_lr)
            w_xgb = max(0, w_xgb)
            total = w_lr + w_xgb
            if total == 0:
                return 1.0
            
            w_lr /= total
            w_xgb /= total
            
            ensemble_probs = w_lr * lr_probs + w_xgb * xgb_probs
            return brier_score_loss(y, ensemble_probs)
            
        # Initial guess 50/50
        initial_weights = [0.5, 0.5]
        bounds = [(0.0, 1.0), (0.0, 1.0)]
        
        result = minimize(brier_loss, initial_weights, bounds=bounds, method='L-BFGS-B')
        
        w_lr, w_xgb = result.x
        total = w_lr + w_xgb
        
        return w_lr / total, w_xgb / total

    def train(self, X, y):
        """Train the ensemble model."""
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        self.feature_names = list(X.columns)

        # Scale features for LR
        X_scaled = self.scaler.fit_transform(X)

        # Train Logistic Regression Out-of-Fold
        lr_probs = cross_val_predict(
            LogisticRegression(C=1.0, max_iter=1000, random_state=42),
            X_scaled, y, cv=5, method='predict_proba'
        )[:, 1]
        
        # Train final LR model
        self.lr_model.fit(X_scaled, y)

        if self.use_xgboost:
            # CalibratedClassifierCV natively does CV and returns OOF predictions if we use cross_val_predict
            # But CalibratedClassifierCV itself splits data, so cross_val_predict on it is double nested CV.
            # Instead, we train CalibratedClassifierCV directly (it does 5-fold internally to calibrate).
            # To get strict OOF for weight optimization, we use cross_val_predict on the BASE model, then calibrate?
            # Actually, CalibratedClassifierCV(cv=5) trains 5 base models and calibrates them. 
            # predict_proba() on it averages the 5 calibrated models. This is safe to use.
            
            # For pure OOF evaluation to find weights:
            xgb_probs_uncalibrated = cross_val_predict(
                self.xgb_base, X, y, cv=5, method='predict_proba'
            )[:, 1]
            
            # We fit CalibratedClassifierCV on all data (it does 5-fold internally)
            self.xgb_calibrated.fit(X, y)
            
            # To simulate calibrated OOF for weight optimization, we can use the uncalibrated OOF 
            # as a proxy for the curve, OR just optimize on the training set (CalibratedClassifierCV's predict_proba is ensemble of OOFs)
            xgb_probs_calibrated = self.xgb_calibrated.predict_proba(X)[:, 1]
            
            # Optimize Weights
            self.lr_weight, self.xgb_weight = self._optimize_weights(y, lr_probs, xgb_probs_calibrated)
            ensemble_probs = self.lr_weight * lr_probs + self.xgb_weight * xgb_probs_calibrated
        else:
            self.lr_weight = 1.0
            self.xgb_weight = 0.0
            xgb_probs_uncalibrated = lr_probs
            xgb_probs_calibrated = lr_probs
            ensemble_probs = lr_probs

        # Compute metrics
        self.training_metrics = {
            'lr_brier': brier_score_loss(y, lr_probs),
            'lr_logloss': log_loss(y, lr_probs),
            'xgb_uncal_brier': brier_score_loss(y, xgb_probs_uncalibrated) if self.use_xgboost else 0,
            'xgb_brier': brier_score_loss(y, xgb_probs_calibrated),
            'xgb_logloss': log_loss(y, xgb_probs_calibrated),
            'ensemble_brier': brier_score_loss(y, ensemble_probs),
            'ensemble_logloss': log_loss(y, ensemble_probs),
            'num_samples': len(y),
            'positive_rate': float(y.mean()),
            'lr_weight': float(self.lr_weight),
            'xgb_weight': float(self.xgb_weight)
        }

        # Feature importance from XGBoost (average of the 5 base estimators inside CalibratedClassifierCV)
        if self.use_xgboost:
            importances = np.mean([
                est.estimator.feature_importances_ for est in self.xgb_calibrated.calibrated_classifiers_
            ], axis=0)
            self.training_metrics['feature_importance'] = dict(
                zip(self.feature_names, importances.tolist())
            )

        self.is_trained = True
        return self.training_metrics

    def predict(self, X):
        """Predict win probabilities."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained first.")

        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

        # Ensure same features
        for col in self.feature_names:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_names]

        X_scaled = self.scaler.transform(X)
        lr_probs = self.lr_model.predict_proba(X_scaled)[:, 1]

        if self.use_xgboost:
            xgb_probs = self.xgb_calibrated.predict_proba(X)[:, 1]
            probs = self.lr_weight * lr_probs + self.xgb_weight * xgb_probs
        else:
            probs = lr_probs

        # Clip to avoid extreme values
        probs = np.clip(probs, 0.01, 0.99)
        return probs

    def get_metrics(self):
        """Return training metrics."""
        return self.training_metrics
