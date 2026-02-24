from __future__ import annotations
from src.analyses.schedule_jobs_dataframe import jobs_metrics_from_operations_df, mean_start_deviation_per_shift_df
from src.domain.Initializer import ExperimentInitializer
from src.Logger import Logger
from src.GA_Experiment_Runner_withoutNotify import run_experiment
from src.domain.Query import ExperimentAnalysisQuery

import argparse
import sys
from decimal import Decimal
import os
from concurrent.futures import ThreadPoolExecutor
from time import time

# ensure repo root on path
sys.path.append(".")


def config_experiment(
    source_name: str,
    absolute_lateness_ratio: float,
    inner_tardiness_ratio: float,
    max_bottleneck_utilization: float,
    sim_sigma: float,
) -> int:
    """
    Lege ein Experiment in der DB an und gib die experiment_id zurück.
    """
    experiment_id = ExperimentInitializer.insert_experiment(
        source_name=source_name,
        absolute_lateness_ratio=absolute_lateness_ratio,
        inner_tardiness_ratio=inner_tardiness_ratio,
        max_bottleneck_utilization=Decimal(f"{max_bottleneck_utilization:.2f}"),
        sim_sigma=sim_sigma,
        experiment_type="GA_Test"
    )
    return experiment_id


def save_csv(df, path):
    """Hilfsfunktion zum parallelen Speichern von CSV-Dateien."""
    df.to_csv(path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run a single GA experiment with optional parameters."
    )
    parser.add_argument("--util", type=float, default=1.00,
                        help="Max bottleneck utilization (default: 1.00)")
    parser.add_argument("--lateness_ratio", type=float, default=0.5,
                        help="Absolute lateness ratio (default: 0.5)")
    parser.add_argument("--tardiness_ratio", type=float,
                        default=0.5, help="Inner tardiness ratio (default: 0.5)")
    parser.add_argument("--sim_sigma", type=float, default=0.25,
                        help="Simulation sigma (default: 0.25)")
    parser.add_argument("--shifts", type=int, default=20,
                        help="Number of shifts to run (default: 20)")

    args, unknown = parser.parse_known_args()

    if unknown:
        print(f"⚠️ Ignoring unknown arguments: {unknown}")

    util = args.util
    lateness_ratio = args.lateness_ratio
    tardiness_ratio = args.tardiness_ratio
    sim_sigma = args.sim_sigma

    # 1) Experiment anlegen
    experiment_id = config_experiment(
        source_name="Fisher and Thompson 10x10",
        absolute_lateness_ratio=lateness_ratio,
        inner_tardiness_ratio=tardiness_ratio,
        max_bottleneck_utilization=util,
        sim_sigma=sim_sigma,
    )

    # 2) Logger
    logger_name = f"single_ga_experiment_{util:.2f}".replace('.', '_')
    logger = Logger(name=logger_name, log_file=f"{logger_name}.log")

    # 3) Experiment starten
    total_shifts = args.shifts
    run_experiment(
        experiment_id=experiment_id,
        shift_length=1440,
        total_shift_number=total_shifts,
        logger=logger,
        time_limit=60 * 60 * 6,
        bound_warmup_time=60 * 60 * 2,
        bound_no_improvement_time=60 * 60 * 2
    )
    start = time()
    # 4) CSV-Dateien vorbereiten
    os.makedirs("output", exist_ok=True)

    experiments_file = f"output/minimalinvasive_experiments_{util:.2f}".replace('.', '_') + ".csv"
    schedules_file = f"output/minimalinvasive_schedules_{util:.2f}".replace('.', '_') + ".csv"
    metrics_file = f"output/ga_job_metrics_{util:.2f}".replace('.', '_') + ".csv"
    dev_file = f"output/ga_start_deviations_{util:.2f}".replace('.', '_') + ".csv"

    # 5) DataFrames erstellen
    df_experiments = ExperimentAnalysisQuery.get_experiments_dataframe(max_bottleneck_utilization=util)
    df_schedules = ExperimentAnalysisQuery.get_schedule_jobs_operations_dataframe(max_bottleneck_utilization=util)
    df_metrics = jobs_metrics_from_operations_df(df_schedules)
    df_dev = mean_start_deviation_per_shift_df(df_schedules)

    # 6) CSVs parallel speichern
    tasks = [
        (df_experiments, experiments_file),
        (df_schedules, schedules_file),
        (df_metrics, metrics_file),
        (df_dev, dev_file),
    ]

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(save_csv, df, path) for df, path in tasks]
        # Optional: Warten, bis alle fertig sind
        for f in futures:
            f.result()
    end = time()
    logger.info(f"GA Experiment {experiment_id} finished. CSVs written to output in {end - start:.2f} seconds.")
