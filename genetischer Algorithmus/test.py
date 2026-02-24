from ga_scheduler import estimate_best_schedule
import random


def main():
    random.seed(1)
    # estimate_best_schedule(
    #    pop_size=50,
    #    gens=100,
    #    csv_path="jobshop_10x10.csv",
    #    verbose=False,
    #    test=False,
    #    tournament_size=4,
    #    crossover_type="order_fixed",
    #    mutation_type="simple_swap",
    #    parallel=False
    # )

    _, makespan, _ = estimate_best_schedule(
        pop_size=967,
        gens=2956,
        csv_path="jobshop_10x10.csv",
        verbose=False,
        test=False,
        tournament_size=7,
        crossover_type="order_random_section",
        mutation_type="scramble",
        cxbx_prob=0.621259238970875,
        mut_prob=0.116953093390106
    )
    print("Makespan:", makespan)


if __name__ == "__main__":
    main()
