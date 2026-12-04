import numpy as np
from sklearn.model_selection import ParameterSampler
from run_models import (
    FIELD_CAT, FIELD_NUM, IDENTIFIERS, LAB_CAT, LAB_NUM, SCREEN, SEARCH_SPACE,
    SEED, TARGET, load_dataset, make_pipeline, metrics, save_csv,
)


ORIGINAL_XGB = 'XGBoost · paper search'
EXTENDED_XGB = 'XGBoost · expanded search'
EXTENDED_LGB = 'LightGBM · expanded search'
PAPER_ITERATIONS = 50
TOTAL_CANDIDATES = 120


def sampling_options(space):
    return {f'model__{key}': values for key, values in space.items()}


def sample(space, n, seed):
    return list(ParameterSampler(sampling_options(space), n_iter=n, random_state=seed))


def with_boosting_schedule(space):
    return [sampling_options(dict(space, learning_rate=[rate], n_estimators=rounds))
            for rate, rounds in [(0.015, [400, 700, 1000]), (0.03, [250, 450, 650]),
                                 (0.05, [150, 300, 500]), (0.08, [100, 200, 350]),
                                 (0.12, [75, 150, 250])]]


def xgb_candidates(seed, original_count):
    original = sample(SEARCH_SPACE['XGBoost'], original_count, seed)
    space = dict(max_depth=[2, 3, 4, 5, 6, 7], min_child_weight=[1, 2, 4, 8, 12, 18],
                 subsample=[0.65, 0.8, 0.9, 1.0], colsample_bytree=[0.65, 0.8, 0.9, 1.0],
                 reg_alpha=[0, 0.05, 0.2, 0.7, 2], reg_lambda=[0.05, 0.3, 1, 3, 8, 16],
                 gamma=[0, 0.03, 0.15, 0.5])
    broad = list(ParameterSampler(with_boosting_schedule(space), n_iter=40, random_state=seed + 1000))
    shallow = dict(space, max_depth=[1, 2, 3], min_child_weight=[2, 4, 8, 12],
                   reg_lambda=[0.3, 1, 3, 8, 16], gamma=[0, 0.05, 0.2, 0.5])
    conservative = list(ParameterSampler(with_boosting_schedule(shallow), n_iter=30, random_state=seed + 2000))
    return original + broad + conservative


def lgb_candidates(seed, total):
    original = sample(SEARCH_SPACE['LightGBM'], 8, seed)
    space = dict(num_leaves=[7, 11, 15, 23, 31, 47], min_child_samples=[5, 9, 15, 20, 28, 40],
                 subsample_freq=[1], subsample=[0.65, 0.8, 0.9, 1.0], colsample_bytree=[0.65, 0.8, 0.9, 1.0],
                 reg_alpha=[0, 0.05, 0.2, 0.7, 2], reg_lambda=[0.05, 0.3, 1, 3, 8, 16],
                 min_split_gain=[0, 0.03, 0.15, 0.5])
    broad = list(ParameterSampler(with_boosting_schedule(space), n_iter=total - len(original), random_state=seed + 1000))
    return original + broad
