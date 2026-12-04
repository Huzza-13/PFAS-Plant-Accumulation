# PFAS accumulation in terrestrial plants

Machine-learning code for the revised manuscript **Patterns and Predictors of Global PFAS Accumulation in Terrestrial Plants and Implications for Dietary Exposure**.

The laboratory dataset contains 768 observations from 21 studies. The field dataset contains 1543 observations from eight studies. Both analyses use Gradient Boosting (GB) with leave-one-study-out (LOSO) validation. The initial comparison of Random Forest, GB, LightGBM and XGBoost uses identical laboratory outer splits. For the selected GB algorithm, each held-out study is predicted with a model tuned on the remaining studies using four-fold cross-validation grouped by study. SHAP values are computed for the held-out observations.

## Reproduce the analysis

The reference results were generated with Python 3.12.3. Use the package versions in `requirements.txt`. Arial is used for the manuscript figures.

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

Outputs are written to `results/`. Pass `--jobs 1` to use a single worker for screening and model tuning. The run trains the models from the bundled workbook and checks regenerated numerical outputs against `reference_results/`. Model performance is on the log10 plant concentration scale. The training-set mean is included as the baseline for each held-out study.

| Analysis | Generated outputs |
| --- | --- |
| Laboratory four-algorithm comparison and GB hyperparameter candidates | `results/LOSO_model_screen/` |
| Laboratory and field LOSO predictions, SHAP and Figure 3 | `results/LOSO_model_screen/GB_tuned/` and `results/Fig3_GB_LOSO/` |
| Descriptor screening and PFAS classification, Figure S4 | `results/FigS4_descriptor_screening/` |
| Base and full laboratory model comparison, Figure S5 | `results/FigS5_GB_LOSO/` |
| Laboratory tissue-stratified SHAP, Figures S6 and S7 | `results/Figs_S6_S7_GB_LOSO/` |
| Compound-level laboratory and field SHAP, Figure S8 | `results/FigS8_GB_LOSO/` |
| Study-level diagnostics, the 12 shared compounds and sensitivity analyses | `results/Pre_results_audit/` |

## Data

`data/modeling.xlsx` contains the laboratory and field records in the order used for the analysis. `data/modeling_provenance.csv` links retained records to published sources by worksheet and row and records the corresponding model inputs. Compound descriptors were calculated before this workflow. The workbook supplies those values and the code reproduces the compound-level correlations and redundancy screening reported in Figure S4.

The repository covers the machine-learning analysis. The previous study–PFAS cross-validation workflow and its corresponding dataset are archived in [the prior Git revision](https://github.com/Huzza-13/PFAS-Plant-Accumulation/tree/6819384507727d1d5aa11963b5493dab2d006b53).
