from src.analyses.schedule_jobs_dataframe import mean_start_deviation_per_shift_df, jobs_metrics_from_operations_df
from src.analyses.fig_experiment import make_combined_figure_startdeviation_tardiness_earliness
import os
import glob
import pandas as pd
from matplotlib import pyplot as plt
import sys

# Repository root auf Pfad setzen
sys.path.append(".")


def plot_and_save_last_experiment(save_dir: str = "output"):
    # Alle Experiment-Dateien finden
    exp_files = glob.glob(os.path.join(
        save_dir, "minimalinvasive_experiments_*.csv"))
    if not exp_files:
        raise FileNotFoundError("Keine Experiment-Dateien gefunden.")

    # Das zuletzt geänderte Experiment-Paar auswählen
    exp_files.sort(key=lambda f: os.path.getmtime(f), reverse=True)
    exp_file = exp_files[0]
    sch_file = exp_file.replace("experiments", "schedules")
    if not os.path.exists(sch_file):
        raise FileNotFoundError(
            f"Kein passendes Schedule-File für {exp_file} gefunden.")

    # CSVs laden
    df_exp = pd.read_csv(exp_file)
    df_sch = pd.read_csv(sch_file)

    # Kennzahlen berechnen
    df_metrics = jobs_metrics_from_operations_df(df_sch)
    df_dev = mean_start_deviation_per_shift_df(df_sch)

    # Experimente filtern, die Daten haben
    valid_ids = [eid for eid in df_exp["Experiment_ID"]
                 if eid in df_metrics["Experiment_ID"].values and eid in df_dev["Experiment_ID"].values]
    if not valid_ids:
        raise ValueError(
            "Keine Experimente mit passenden Schedule-Daten gefunden.")

    # Nur das letzte Experiment plotten
    last_eid = valid_ids[-1]
    fig = make_combined_figure_startdeviation_tardiness_earliness(
        df_dev=df_dev,
        df_metrics=df_metrics,
        experiment_id=last_eid,
        y_step=60,
        y_max=1200,
        title=f"Experiment {last_eid}"
    )

    # Plot speichern
    os.makedirs(save_dir, exist_ok=True)
    out_file = os.path.join(save_dir, f"experiment_{last_eid}_combined.png")
    fig.savefig(out_file, dpi=200)
    print(f"Plot gespeichert unter: {out_file}")


if __name__ == "__main__":

    plot_and_save_last_experiment()
