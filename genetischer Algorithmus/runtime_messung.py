import itertools
import pandas as pd
import os
import time
from ga_scheduler import estimate_best_schedule  # Keine Memory-Messung mehr im GA


def run_runtime_experiments():
    COLUMNS_RUNTIME = [
        "Problem", "PopSize", "Generations", "Selection", "Crossover",
        "Mutation", "CrossoverProb", "MutationProb", "BestMakespan", "ElapsedTime(s)", "Last_Progress_Gen"
    ]

    seeds = [1,2, 3]
    problems = {"10x10": "jobshop_10x10.csv"}
    pop_sizes = [50, 200, 500]
    generations = [50, 500, 1000, 5000]
    tournament_sizes = [4, 10, 50]
    crossover_types = ["order_fixed", "order_random_section"]
    mutation_types = ["inversion", "scramble"]
    cxbx_prob = 1.0
    mut_probs = [0.01, 0.05]

    for seed in seeds:
        print(f"\n==============================")
        print(f"Starte Runtime-Experimente mit Seed: {seed}")

        runtime_csv = f"runtime_seed{seed}.csv"
        if not os.path.exists(runtime_csv):
            pd.DataFrame(columns=COLUMNS_RUNTIME).to_csv(
                runtime_csv, index=False)

        for problem_name, problem_csv in problems.items():
            for pop_size, gens, tourn, cross, mut, mut_prob in itertools.product(
                pop_sizes, generations, tournament_sizes, crossover_types, mutation_types, mut_probs
            ):
                print(
                    f"Problem={problem_name}, PopSize={pop_size}, Generations={gens}, Tournament={tourn}, Crossover={cross}, Mutation={mut}, MutationProb={mut_prob}")

                start = time.perf_counter()
                best, makespan, last_progress_gen = estimate_best_schedule(
                    pop_size=pop_size,
                    gens=gens,
                    csv_path=problem_csv,
                    verbose=False,
                    test=True,
                    tournament_size=tourn,
                    crossover_type=cross,
                    mutation_type=mut,
                    cxbx_prob=cxbx_prob,
                    mut_prob=mut_prob
                )
                elapsed = time.perf_counter() - start

                df = pd.DataFrame([{
                    "Problem": problem_name,
                    "PopSize": pop_size,
                    "Generations": gens,
                    "Selection": tourn,
                    "Crossover": cross,
                    "Mutation": mut,
                    "CrossoverProb": cxbx_prob,
                    "MutationProb": mut_prob,
                    "BestMakespan": makespan,
                    "ElapsedTime(s)": elapsed,
                    "Last_Progress_Gen": last_progress_gen
                }], columns=COLUMNS_RUNTIME)

                df.to_csv(runtime_csv, mode="a", index=False, header=False)


def main():
    run_runtime_experiments()
    print("\nAlle Runtime-Experimente abgeschlossen!")


if __name__ == "__main__":
    main()