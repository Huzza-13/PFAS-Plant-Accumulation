"""Reproduce the revised PFAS analysis from the frozen input tables."""
import argparse
from pathlib import Path
from runpy import run_path
import sys

import matplotlib as mpl
import pandas as pd


ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def run(script, *arguments):
    filename = SCRIPTS / script
    print(f"\nRunning {script}", flush=True)
    command_line = sys.argv
    sys.argv = [str(filename), *(str(arg) for arg in arguments)]
    try:
        with mpl.rc_context():
            run_path(str(filename), run_name="__main__")
    finally:
        sys.argv = command_line


def check_reference_results():
    reference = ROOT / "reference_results"
    paths = {
        "Lab_LOSO_four_algorithm_summary.csv": "LOSO_model_screen/Lab_LOSO_four_algorithm_summary.csv",
        "GB_LOSO_candidate_parameters.csv": "LOSO_model_screen/GB_LOSO_candidate_parameters.csv",
        "Lab_LOSO_summary.csv": "LOSO_model_screen/GB_tuned/LOSO_summary.csv",
        "Field_LOSO_summary.csv": "Fig3_GB_LOSO/Field/LOSO_summary.csv",
        "Lab_LOSO_SHAP_ranking.csv": "Fig3_GB_LOSO/Lab_LOSO_SHAP_ranking.csv",
        "Field_LOSO_SHAP_ranking.csv": "Fig3_GB_LOSO/Field_LOSO_SHAP_ranking.csv",
        "Fig_S5_LOSO_summary.csv": "FigS5_GB_LOSO/Fig_S5_LOSO_summary.csv",
        "GB_LOSO_SHAP_12_shared_compounds.csv": "Pre_results_audit/GB_LOSO_SHAP_12_shared_compounds.csv",
        "Lab_tissue_GB_LOSO_SHAP.csv": "Pre_results_audit/Lab_tissue_GB_LOSO_SHAP.csv",
        "S8_compound_descriptor_correlations.csv": "FigS8_GB_LOSO/S8_compound_descriptor_correlations.csv",
        "Fig_S4_Pearson_matrix.csv": "FigS4_descriptor_screening/Fig_S4_Pearson_matrix.csv",
        "GB_sensitivity_performance.csv": "Pre_results_audit/GB_sensitivity_performance.csv",
    }
    for name, path in paths.items():
        expected = pd.read_csv(reference / name)
        actual = pd.read_csv(RESULTS / path)
        if name == "GB_sensitivity_performance.csv":
            expected = pd.concat([pd.read_csv(reference / "Lab_omit_largest_study_performance.csv"), expected],
                                 ignore_index=True)
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-7, atol=1e-10,
                                      obj=name)
    print(f"Verified {len(paths)} regenerated tables against the reference results.", flush=True)


def reproduce_ml(jobs):
    from run_lab768_validation import LOSO_CANDIDATES, base_pipeline, select_candidates

    workbook = DATA / "modeling.xlsx"
    ledger = DATA / "modeling_provenance.csv"
    screening = RESULTS / "LOSO_model_screen"
    lab = screening / "GB_tuned"
    figure3 = RESULTS / "Fig3_GB_LOSO"
    field = figure3 / "Field"
    descriptor_figure = RESULTS / "FigS5_GB_LOSO"
    base = descriptor_figure / "Base"
    audit = RESULTS / "Pre_results_audit"

    run("run_lab_loso_screen.py", workbook, screening, "--jobs", jobs)
    scores = pd.read_csv(screening / "Lab_LOSO_four_algorithm_summary.csv")
    winner = scores.loc[scores.RMSE.idxmin(), "Algorithm"]
    if winner != "Gradient Boosting":
        raise RuntimeError(f"The screening winner changed to {winner}. Check the environment and inputs.")

    defaults = base_pipeline(winner).get_params()
    candidates = select_candidates(winner, LOSO_CANDIDATES)
    parameters = ("learning_rate", "n_estimators", "max_depth", "max_leaf_nodes", "min_samples_leaf")
    keys = [f"model__{name}" for name in parameters]
    table = pd.DataFrame(
        [[candidate.get(key, defaults[key]) for key in keys] for candidate in candidates],
        columns=parameters, dtype=object,
    )
    table.index = range(1, len(table) + 1)
    table.to_csv(screening / "GB_LOSO_candidate_parameters.csv", index_label="configuration", na_rep="None")
    run("run_lab_loso_screen.py", workbook, lab, "--jobs", jobs, "--tune", winner)
    run("run_field1543_loso.py", workbook, field, "--jobs", jobs, "--algorithm", winner)
    run("plot_oof_shap.py", workbook, lab, field, figure3, "--algorithm", winner,
        "--main-figure", "Fig3_GB_LOSO")

    run("draw_fig_s4.py", workbook, "--output", RESULTS / "FigS4_descriptor_screening")
    run("run_lab_loso_screen.py", workbook, base, "--jobs", jobs, "--tune", winner,
        "--without-molecular-descriptors")
    run("plot_s7_gb_loso.py", workbook, base, lab, descriptor_figure)
    run("verify_gb_pre_results.py", workbook, ledger, audit)
    run("plot_S6_S7.py")
    run("plot_S8.py")
    run("audit_gb_sensitivity.py", workbook, ledger, audit)
    check_reference_results()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, help="Parallel workers for model tuning")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    sys.path.insert(0, str(SCRIPTS))
    reproduce_ml(args.jobs)


if __name__ == "__main__":
    main()
