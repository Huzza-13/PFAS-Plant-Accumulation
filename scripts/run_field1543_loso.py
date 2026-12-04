import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import xgboost

from run_lab768_validation import FROZEN_HASH, outer_validation
from run_models import FIELD_CAT, FIELD_NUM, SCREEN, load_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('workbook', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--algorithm', choices=SCREEN, default='Gradient Boosting')
    parser.add_argument('--jobs', type=int, default=5)
    args = parser.parse_args()
    digest = hashlib.sha256(args.workbook.read_bytes()).hexdigest()
    assert digest == FROZEN_HASH
    data, X, y, compound_groups = load_dataset(args.workbook, 'Field model', FIELD_CAT, FIELD_NUM)
    assert len(data) == 1543 and data['Reference'].nunique() == 8 and compound_groups.nunique() == 67
    assert len(X.columns) == 11 and xgboost.__version__ == '2.1.4'
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    selected = args.algorithm
    print(f'Field LOSO: {selected}, {len(y)} rows, 8 studies', flush=True)
    outer_validation('LOSO', selected, data, X, y, data['Reference'], args.jobs, out,
                         categorical=FIELD_CAT, numeric=FIELD_NUM)
    (out / 'LOSO_provenance.json').write_text(json.dumps({'sha256': digest, 'algorithm': selected,
            'xgboost_version': xgboost.__version__, 'scikit_learn_version': version('scikit-learn'),
            'predictors': list(X.columns), 'outer_group': 'Reference',
            'inner_group': 'Reference', 'inner_folds': 4, 'n': len(y), 'studies': 8}, indent=2), encoding='utf-8')
    assert hashlib.sha256(args.workbook.read_bytes()).hexdigest() == digest


if __name__ == '__main__':
    main()
