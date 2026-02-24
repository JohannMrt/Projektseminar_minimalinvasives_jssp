import itertools
import pandas as pd
import os
from ga_scheduler import estimate_best_schedule  # Deine Funktion


def main():

    COLUMNS = [
        "Problem",
        "PopSize",
        "Generations",
        "Selection",
        "Crossover",
        "Mutation",
        "CrossoverProb",
        "MutationProb",
        "BestMakespan",
        "ElapsedTime(s)",
        "MemoryUsage(MB)",
        "Last_Progress_Gen"
    ]
    seeds = [42, 123, 456]  # Beispiel-Seeds für Reproduzierbarkeit

    problems = {
        # "5x5": "jobshop_5x5.csv",
        "10x10": "jobshop_10x10.csv",
    }

    pop_sizes = [50, 200, 500]
    generations = [50, 500, 1000, 5000]  # 1000, 5000, 10000]
    # selection_types = ["tournament_2", "tournament_2","tournament_3", "roulette"]
    tournament_sizes = [4, 10, 50]
    crossover_types = ["order_fixed", "order_random_section"]
    mutation_types = ["inversion", "scramble"]
    # cxbx_probs = [1.0]
    cxbx_prob = 1.0
    mut_probs = [0.01, 0.05]

    for seed in seeds:
        print(f"\n==============================")
        print(f"Starte Experimente mit Seed: {seed}")

        csv_file = f"jobshop_experiment_results_{seed}.csv"
        # Falls Datei nicht existiert, Kopfzeile schreiben
        if not os.path.exists(csv_file):
            df_header = pd.DataFrame(columns=COLUMNS)
            df_header.to_csv(csv_file, index=False)

        # Systematisch alle Kombinationen durchprobieren
        for problem_name, problem_csv in problems.items():
            for pop_size, gens, tournament_size, crossover, mutation, mut_prob in itertools.product(
                pop_sizes, generations, tournament_sizes, crossover_types, mutation_types, mut_probs
            ):
                print("\n==========================================")
                print(
                    f"Problem: {problem_name}, PopSize: {pop_size}, Generations: {gens}, "
                    f"Selection: {tournament_size}, Crossover: {crossover}, Mutation: {mutation}, MutationProb: {mut_prob}")
                print("==========================================\n")

                try:
                    best, makespan, elapsed_time, memory_usage, last_progress_gen = estimate_best_schedule(
                        pop_size=pop_size,
                        gens=gens,
                        csv_path=problem_csv,
                        verbose=False,
                        test=True,
                        tournament_size=tournament_size,
                        crossover_type=crossover,
                        mutation_type=mutation,
                        cxbx_prob=cxbx_prob,
                        mut_prob=mut_prob
                    )

                    result = pd.DataFrame([{
                        "Problem": problem_name,
                        "PopSize": pop_size,
                        "Generations": gens,
                        "Selection": tournament_size,
                        "Crossover": crossover,
                        "Mutation": mutation,
                        "CrossoverProb": cxbx_prob,
                        "MutationProb": mut_prob,
                        "BestMakespan": makespan,
                        "ElapsedTime(s)": elapsed_time,
                        "MemoryUsage(MB)": memory_usage,
                        "Last_Progress_Gen": last_progress_gen
                    }], columns=COLUMNS)

                    # Ergebnis direkt anhängen
                    result.to_csv(csv_file, mode='a',
                                  index=False, header=False)

                except Exception as e:
                    print(f"Fehler bei dieser Kombination: {e}")
                    # Optional: Fehler auch protokollieren
                    error_result = pd.DataFrame([{
                        "Problem": problem_name,
                        "PopSize": pop_size,
                        "Generations": gens,
                        "Selection": tournament_size,
                        "Crossover": crossover,
                        "Mutation": mutation,
                        "CrossoverProb": cxbx_prob,
                        "MutationProb": mut_prob,
                        "BestMakespan": None,
                        "ElapsedTime(s)": None,
                        "MemoryUsage(MB)": None,
                        "Last_Progress_Gen": None,
                        "Error": str(e)
                    }])
                    # Falls du Fehler protokollieren willst, kannst du z.B. eine separate Datei verwenden
                    # error_result.to_csv("error_log.csv", mode='a', index=False, header=not os.path.exists("error_log.csv"))

        print(
            f"\nAlle Ergebnisse für Seed {seed} werden in {csv_file} gespeichert.")


if __name__ == "__main__":
    main()
