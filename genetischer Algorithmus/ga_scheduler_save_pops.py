import random
from deap import base, creator, tools
from model import JobShopModel
import operators
from output import report, plot_gantt
import multiprocessing


def estimate_best_schedule(
    pop_size=10,
    gens=50,
    csv_path=None,
    verbose=False,
    test=False,
    tournament_size=10,
    crossover_type="order_random_section",
    mutation_type="inversion",
    cxbx_prob=0.9,
    mut_prob=0.1,
    parallel=False
):

    model = JobShopModel(csv_path=csv_path, test=test)
    all_pops = []
    
    if not test:
        print(
            f"Model geladen: {model.n_jobs} Jobs, {model.n_machines} Maschinen\n")

    # DEAP setup
    if "FitnessMin" not in creator.__dict__:
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))

    if "Individual" not in creator.__dict__:
        creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()
    toolbox.register("individual", operators.init_individual,
                     creator.Individual, model)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("mate", operators.crossover)
    toolbox.register("mutate", operators.mutate)

    toolbox.register("select", tools.selTournament, tournsize=tournament_size)

    toolbox.register("evaluate", operators.evaluate, model=model)

    # PARALLEL OPTION
    pool = None
    if parallel:
        pool = multiprocessing.Pool()
        toolbox.register("map", pool.map)
    else:
        toolbox.register("map", map)

    # Start population
    pop = toolbox.population(n=pop_size)
    fitnesses = toolbox.map(toolbox.evaluate, pop)
    for ind, fit in zip(pop, fitnesses):
        ind.fitness.values = fit

    if not test:
        for i, ind in enumerate(pop):
            print(
                f"Initiale Lösung {i+1}: {ind}\tMakespan = {ind.fitness.values[0]}")

    old_best = float('inf')
    last_progress_gen = 0

    # Evolution
    for gen in range(1, gens + 1):
        all_pops.append(pop.copy())
        

        if not test:
            print("\n================================")
            print(f"GENERATION {gen}")
            print("================================")

        # Selection
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))

        # Crossover
        for c1, c2 in zip(offspring[::2], offspring[1::2]):

            if verbose:
                print("\nCrossover:")
                print(" Eltern 1:", c1)
                print(" Eltern 2:", c2)

            if random.random() < cxbx_prob:
                toolbox.mate(c1, c2, type=crossover_type)

            if verbose:
                print(" -> Kind 1:", c1)
                print(" -> Kind 2:", c2)

            del c1.fitness.values
            del c2.fitness.values

        # Mutation
        for ind in offspring:
            if random.random() < 0.5:
                if verbose:
                    print("\nMutation:")
                    print(" Vorher:", ind)
                if random.random() < mut_prob:
                    toolbox.mutate(ind, type=mutation_type)
                if verbose:
                    print(" Nachher:", ind)
                del ind.fitness.values

        # Re-evaluate
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        if invalid:
            fitnesses = toolbox.map(toolbox.evaluate, invalid)
            for ind, fit in zip(invalid, fitnesses):
                ind.fitness.values = fit

        # Elitism
        pop[:] = tools.selBest(pop + offspring, pop_size)

        # Remove duplicates
        unique_pop = []
        seen = set()

        for ind in pop:
            ind_tuple = tuple(ind)
            if ind_tuple not in seen:
                seen.add(ind_tuple)
                unique_pop.append(ind)
            else:
                mutated_ind = toolbox.clone(ind)
                max_attempts = 100
                attempts = 0

                while attempts < max_attempts:
                    toolbox.mutate(mutated_ind)
                    mutated_tuple = tuple(mutated_ind)
                    if mutated_tuple not in seen:
                        seen.add(mutated_tuple)
                        mutated_ind.fitness.values = toolbox.evaluate(
                            mutated_ind)
                        unique_pop.append(mutated_ind)
                        break
                    attempts += 1

                if attempts == max_attempts:
                    new_ind = toolbox.individual()
                    new_ind.fitness.values = toolbox.evaluate(new_ind)
                    unique_pop.append(new_ind)
                    print(
                        "[Warnung] Konnte kein einzigartiges Individuum durch Mutation erzeugen, neues erstellt")

        pop[:] = unique_pop

        # Logging
        best = tools.selBest(pop, 1)[0]
        if best.fitness.values[0] < old_best:
            old_best = best.fitness.values[0]
            last_progress_gen = gen

        if not test:
            print(f"\nbeste Lösung der Generation {gen}:")
            print(f"Chromosom: {best}")
            print(f"Makespan: {best.fitness.values[0]:.2f}")
            print(f"letzte Verbesserung in Generation: {last_progress_gen}")

        if verbose:
            decoded = operators.decode_schedule(best, model)
            makespan, gantt_data = model.evaluate_schedule_with_times(decoded)
            plot_gantt(gantt_data, model.n_machines)

    # Final solution
    best = tools.selBest(pop, 1)[0]
    decoded = operators.decode_schedule(best, model)
    makespan, gantt_data = model.evaluate_schedule_with_times(decoded)

    # Close pool
    if parallel and pool:
        pool.close()
        pool.join()

    if not test:
        print("\n==============================")
        print("\nbeste Lösung:")
        print(f"Chromosom: {best}")
        print(f"Makespan: {best.fitness.values[0]}")
        print(f"letzte Verbesserung in Generation: {last_progress_gen}")
        print("==============================")

    return best, best.fitness.values[0], last_progress_gen
