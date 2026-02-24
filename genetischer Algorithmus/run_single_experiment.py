# run_single_experiment.py
import sys
from ga_scheduler import estimate_best_schedule

if __name__ == "__main__":
    pop_size = int(sys.argv[1])
    gens = int(sys.argv[2])
    csv_path = sys.argv[3]
    tournament_size = int(sys.argv[4])
    crossover = sys.argv[5]
    mutation = sys.argv[6]
    mut_prob = float(sys.argv[7])

    estimate_best_schedule(
        pop_size=pop_size,
        gens=gens,
        csv_path=csv_path,
        test=True,
        verbose=False,
        tournament_size=tournament_size,
        crossover_type=crossover,
        mutation_type=mutation,
        cxbx_prob=1.0,
        mut_prob=mut_prob
    )
