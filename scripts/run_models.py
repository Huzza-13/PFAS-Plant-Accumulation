from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


SEED = 2026
TARGET = 'Log PFASs concentration'
IDENTIFIERS = ['Reference', 'PFASs Name']
DESCRIPTORS = ['Chi3v', 'MinPartialCharge', 'TPSA', 'ALogP', 'GATS3c', 'SpMin8_Bhi']
LAB_CAT = ['Plant tissue group classify', 'Morphotypes']
FIELD_CAT = ['Plant tissue group', 'Morphotype']
LAB_NUM = ['Soil pH', 'SOM', 'Exposure Concentration', 'Growth Duration', 'Growth Temperature', *DESCRIPTORS]
FIELD_NUM = ['Soil pH', 'SOM', 'Measured soil concentration of the corresponding PFAS', *DESCRIPTORS]

# Fixed candidate settings from submitted script 11.
SCREEN = {
    'Random Forest': RandomForestRegressor(n_estimators=500, max_depth=None, min_samples_leaf=2,
                                           random_state=SEED, n_jobs=2),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=300, learning_rate=0.03, max_depth=3,
                                                   random_state=SEED),
    'LightGBM': LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                              reg_alpha=0.1, reg_lambda=0.1, random_state=SEED, verbosity=-1, n_jobs=2),
    'XGBoost': XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=4, min_child_weight=3,
                             subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                             objective='reg:squarederror', random_state=SEED, n_jobs=2),
}

# XGBoost search space is the one used by submitted script 05.
SEARCH_SPACE = {
    'XGBoost': dict(n_estimators=[200, 300, 400, 500, 700, 900],
                    learning_rate=[0.01, 0.02, 0.03, 0.05, 0.08, 0.10], max_depth=[2, 3, 4, 5, 6],
                    min_child_weight=[1, 2, 3, 5, 8, 10], subsample=[0.6, 0.7, 0.8, 0.9, 1.0],
                    colsample_bytree=[0.6, 0.7, 0.8, 0.9, 1.0], reg_alpha=[0, 0.01, 0.05, 0.1, 0.5, 1.0],
                    reg_lambda=[0.1, 0.5, 1, 2, 5, 10]),
    'Random Forest': dict(n_estimators=[300, 500], max_depth=[None, 10, 20], min_samples_leaf=[1, 3]),
    'Gradient Boosting': dict(n_estimators=[200, 300], learning_rate=[0.03, 0.05], max_leaf_nodes=[15, 31]),
    'LightGBM': dict(n_estimators=[300, 500], learning_rate=[0.03, 0.05], num_leaves=[15, 31]),
}


def load_dataset(workbook, sheet, categorical, numeric):
    data = pd.read_excel(workbook, sheet_name=sheet, dtype={'Reference': str})
    data.insert(0, 'Excel_row', data.index + 2)
    data = data.dropna(how='all', subset=list(data.columns[1:])).reset_index(drop=True)
    features = categorical + numeric
    required = [*IDENTIFIERS, TARGET, *features]
    if data[required].isna().any().any():
        raise ValueError(f'{sheet} has missing values in a required column')
    if not np.isfinite(data[[TARGET, *numeric]].to_numpy(dtype=float)).all():
        raise ValueError(f'{sheet} has a nonfinite numeric model input')
    groups = data['Reference'].astype(str) + '_' + data['PFASs Name'].astype(str)
    return data, data[features], data[TARGET], groups


def make_pipeline(model, categorical, numeric):
    preprocessor = ColumnTransformer([
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical),
        ('numerical', 'passthrough', numeric),
    ], verbose_feature_names_out=False)
    return Pipeline([('preprocess', preprocessor), ('model', clone(model))])


def metrics(y, prediction):
    return {'R2': r2_score(y, prediction), 'RMSE': float(np.sqrt(mean_squared_error(y, prediction))),
            'MAE': mean_absolute_error(y, prediction)}


def save_csv(frame, output, name):
    frame.to_csv(output / name, index=False, encoding='utf-8-sig')
