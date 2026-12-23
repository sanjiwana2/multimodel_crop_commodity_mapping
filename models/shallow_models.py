from typing import Dict, Any
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

# Optional imports for advanced gradient boosting libraries
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False


def get_shallow_models(fast_mode: bool = False, include_mlp: bool = False) -> Dict[str, Dict[str, Any]]:
    """
    Returns dictionary of shallow models and their GridSearchCV hyperparameter grids.
    Reference: shallow_learning2.ipynb
    fast_mode: If True, uses a compact hyperparameter grid for fast verification.
    include_mlp: Set to False by default to avoid known Windows OpenBLAS segfaults in sklearn MLP.
    """
    if fast_mode:
        param_grids = {
            'RandomForest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [100],
                    'max_depth': [15, None],
                    'min_samples_split': [2, 5]
                }
            },
            'ExtraTrees': {
                'model': ExtraTreesClassifier(random_state=42),
                'params': {
                    'n_estimators': [100],
                    'max_depth': [15, None],
                }
            },
            'GradientBoosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [100],
                    'learning_rate': [0.1],
                    'max_depth': [3, 5]
                }
            },
            'SVC': {
                'model': SVC(probability=True, random_state=42),
                'params': {
                    'kernel': ['rbf'],
                    'C': [1.0, 10.0]
                }
            }
        }
        if include_mlp:
            param_grids['MLP'] = {
                'model': MLPClassifier(random_state=42, max_iter=200),
                'params': {'hidden_layer_sizes': [(100,)], 'activation': ['relu']}
            }
    else:
        # Full parameter grids as defined in shallow_learning2.ipynb
        param_grids = {
            'RandomForest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [None, 15, 25],
                    'min_samples_split': [2, 5],
                    'min_samples_leaf': [1, 2]
                }
            },
            'ExtraTrees': {
                'model': ExtraTreesClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [None, 15, 25],
                    'min_samples_split': [2, 5],
                    'min_samples_leaf': [1, 2]
                }
            },
            'GradientBoosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.05, 0.1],
                    'max_depth': [3, 5],
                    'min_samples_split': [2, 5]
                }
            },
            'SVC': {
                'model': SVC(probability=True, random_state=42),
                'params': {
                    'kernel': ['linear', 'rbf'],
                    'C': [0.1, 1, 10],
                    'gamma': ['scale', 'auto']
                }
            }
        }
        if include_mlp:
            param_grids['MLP'] = {
                'model': MLPClassifier(random_state=42, max_iter=300),
                'params': {
                    'hidden_layer_sizes': [(100,), (50, 50)],
                    'activation': ['relu', 'tanh'],
                    'solver': ['adam']
                }
            }

    # Add XGBoost if installed
    if XGB_AVAILABLE:
        param_grids['XGBoost'] = {
            'model': xgb.XGBClassifier(random_state=42, eval_metric='mlogloss'),
            'params': {
                'n_estimators': [100, 200] if not fast_mode else [100],
                'learning_rate': [0.05, 0.1] if not fast_mode else [0.1],
                'max_depth': [3, 5]
            }
        }

    # Add LightGBM if installed
    if LGBM_AVAILABLE:
        param_grids['LightGBM'] = {
            'model': lgb.LGBMClassifier(random_state=42, verbose=-1),
            'params': {
                'n_estimators': [100, 200] if not fast_mode else [100],
                'learning_rate': [0.05, 0.1] if not fast_mode else [0.1],
                'max_depth': [3, 5]
            }
        }

    return param_grids
