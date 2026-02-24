import optuna
from ga_scheduler import estimate_best_schedule

# Problem-Liste (kannst du erweitern)
problems = {
    "5x5": "jobshop_5x5.csv",
    "10x10": "jobshop_10x10.csv"
}

# Wähle das aktuelle Problem
current_problem_name = "10x10"
current_csv_path = problems[current_problem_name]


# Zielfunktion für Optuna
def objective(trial):
    # Parametervorschläge
    pop_size = trial.suggest_int("pop_size", 50, 1000)
    gens = trial.suggest_int("generations", 50, 5000)
    # max_tourn = min(pop_size, 100)  # z.B. max 10
    tournament_size = trial.suggest_int(
        "tournament_size", 4, 50)
    crossover_type = trial.suggest_categorical(
        "crossover_type", ["order_fixed", "order_random_section"])
    mutation_type = trial.suggest_categorical(
        "mutation_type", ["inversion", "scramble"])
    cxbx_prob = trial.suggest_float("cxbx_prob", 0.5, 1.0)
    mut_prob = trial.suggest_float("mut_prob", 0.0, 0.5)

    # GA ausführen (Testmodus, damit keine Plots)
    _, makespan, _ = estimate_best_schedule(
        pop_size=pop_size,
        gens=gens,
        csv_path=current_csv_path,
        verbose=False,
        test=True,
        tournament_size=tournament_size,
        crossover_type=crossover_type,
        mutation_type=mutation_type,
        cxbx_prob=cxbx_prob,
        mut_prob=mut_prob
    )

    # return makespan + 0.01 * pop_size + 0.001 * gens  # Optuna minimiert den Makespan
    return makespan  # Optuna minimiert den Makespan


if __name__ == "__main__":
    # seeds = [0, 42, 666]  # Du kannst hier weitere Seeds hinzufügen
    # seeds = [42, 666]  # Du kannst hier weitere Seeds hinzufügen
    # for seed in seeds:
    #    print(f"\nStarte Optuna-Optimierung für Seed: {seed}")
    #    # Datenbank-Pfad (SQLite)
    #    db_path = f"optuna_{current_problem_name}_{seed}.db"
    #
    #    # Studie erstellen oder laden
    #    study = optuna.create_study(
    #        study_name=f"ga_optimization_{current_problem_name}_{seed}",
    #        storage=f"sqlite:///{db_path}",
    #        direction="minimize",
    #        load_if_exists=True  # existierende Studie laden
    #    )
    #
    #    # Optimierung starten (oder fortsetzen)
    #    # n_jobs >1 für parallele Trials
    #    study.optimize(objective, n_trials=2000, n_jobs=1, catch=(Exception,))
    #
    #    # Beste Ergebnisse ausgeben
    #    print(
    #        f"Beste Parameter für {current_problem_name}:", study.best_params)
    #    print(f"Bester Makespan für {current_problem_name}:", study.best_value)
    #
    #    # Alle Trials als DataFrame speichern
    #    df = study.trials_dataframe()
    #    df.to_csv(
    #        f"optuna_results_{current_problem_name}_{seed}.csv", index=False)

    seed = 3
    print(f"\nStarte Optuna-Optimierung für Seed: {seed}")
    # Datenbank-Pfad (SQLite)
    db_path = f"optuna_{current_problem_name}_{seed}.db"

    # Studie erstellen oder laden
    study = optuna.create_study(
        study_name=f"ga_optimization_{current_problem_name}_{seed}",
        storage=f"sqlite:///{db_path}",
        direction="minimize",
        load_if_exists=True  # existierende Studie laden
    )

    # Optimierung starten (oder fortsetzen)
    # n_jobs >1 für parallele Trials
    study.optimize(objective, n_trials=2000, n_jobs=1, catch=(Exception,))

    # Beste Ergebnisse ausgeben
    print(
        f"Beste Parameter für {current_problem_name}:", study.best_params)
    print(f"Bester Makespan für {current_problem_name}:", study.best_value)

    # Alle Trials als DataFrame speichern
    df = study.trials_dataframe()
    df.to_csv(
        f"optuna_results_{current_problem_name}_{seed}.csv", index=False)
