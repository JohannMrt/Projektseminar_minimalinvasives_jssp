import os
import sys
import pandas as pd
from matplotlib import pyplot as plt

# Ensure the repository root is on sys.path so `src` package can be imported
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..')))

from src.analyses.schedule_jobs_dataframe import mean_start_deviation_per_shift_df, jobs_metrics_from_operations_df
from src.analyses.fig_experiment import make_combined_figure_startdeviation_tardiness_earliness



def get_experiment_string(df, experiment_id):
    row = df[df["Experiment_ID"] == experiment_id].iloc[0]
    return (
        f"Experiment {experiment_id}\n"
        f"lateness/deviation = {row['Abs Lateness Ratio']:.2f}, "
        f"tardiness/earliness = {row['Inner Tardiness Ratio']:.2f}, "
        f"bottleneck utilization = {row['Max Bottleneck Utilization']:.2f} "
        f"(sigma = {row['Sim Sigma']:.2f})"
    )


if __name__ == "__main__":
    max_utilization = 0.80

    experiments_file_path = f"output/minimalinvasive_experiments_{max_utilization:.2f}".replace(
        ".", "_")

    schedules_file_path = f"output/minimalinvasive_schedules_{max_utilization:.2f}".replace(
        ".", "_")

    df_experiments = pd.read_csv(f"{experiments_file_path}.csv")

    df_schedules = pd.read_csv(f"{schedules_file_path}.csv")

    df_metrics = jobs_metrics_from_operations_df(df_schedules)
    df_dev = mean_start_deviation_per_shift_df(df_schedules)

    experiment_ids = df_experiments["Experiment_ID"].tolist()

    # Only iterate experiments that have corresponding schedule / deviation data
    dev_exps = set(df_dev["Experiment_ID"].unique()
                   ) if not df_dev.empty else set()
    metrics_exps = set(
        df_metrics["Experiment_ID"].unique()) if not df_metrics.empty else set()
    valid_exps = [eid for eid in experiment_ids if (
        eid in dev_exps and eid in metrics_exps)]
    missing = [eid for eid in experiment_ids if eid not in valid_exps]
    if missing:
        print(
            f"⚠️ Skipping experiments because no schedule/dev data found: {missing}")
    if not valid_exps:
        print("❌ No experiments with schedule data found. Have you run the experiments to generate schedules?")
    for experiment_id in valid_exps:
        make_combined_figure_startdeviation_tardiness_earliness(
            df_dev=df_dev,
            df_metrics=df_metrics,
            experiment_id=experiment_id,
            y_step=60,
            y_max=720,
            title=f"{get_experiment_string(df_experiments, experiment_id)}"
        )
        plt.show()
