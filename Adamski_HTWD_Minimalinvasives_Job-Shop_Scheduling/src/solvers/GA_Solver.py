import random
import multiprocessing
import os
from collections import defaultdict
from tabnanny import verbose
from typing import Optional, Dict, List, Tuple

from deap import base, creator, tools, algorithms

from src.Logger import Logger
from src.domain.Collection import LiveJobCollection


class Solver:
    def __init__(self, jobs_collection: LiveJobCollection, logger: Logger, schedule_start: int = 0, verbose: bool = False, multiprocessing: bool = False):
        self.logger = logger
        self.jobs_collection = jobs_collection
        self.schedule_start = schedule_start

        # Ergebnisvariablen
        self.best_value: Optional[int] = None
        self.best_individual = None
        self.best_schedule: List[Tuple[str, int, str, int, int, int]] = []
        self.model_completed = False

        self.verbose = verbose
        self.multiprocessing = multiprocessing
    # -----------------------------------------------------------
    # Hilfsfunktionen
    # -----------------------------------------------------------

    def _extract_problem(self):
        jobs_ops = {}
        earliest_start = {}
        due_date = {}
        machines = set()
        for job in self.jobs_collection.values():
            earliest_start[job.id] = int(
                getattr(job, "earliest_start", 0) or 0)
            due_date[job.id] = int(getattr(job, "due_date", 0) or 0)
            ops_sorted = sorted(
                job.operations, key=lambda op: op.position_number)
            seq = []
            for op in ops_sorted:
                m = str(op.machine_name)
                d = int(op.duration)
                machines.add(m)
                seq.append((m, d))
            jobs_ops[job.id] = seq
        return jobs_ops, earliest_start, due_date, machines

    def _build_operation_index(self, jobs_ops):
        op_list = []
        for j, ops in jobs_ops.items():
            for k, (m, d) in enumerate(ops):
                op_list.append((j, k, m, d))
        return op_list

    def _decode(self, perm, op_list, earliest_start):
        next_needed = {j: 0 for j, *_ in op_list}
        machines = {m for (_, _, m, _) in op_list}

        machine_free = {m: 0 for m in machines}
        job_free = defaultdict(int)
        for j in next_needed:
            job_free[j] = earliest_start.get(j, 0)

        schedule = []
        queue = list(perm)
        while queue:
            op_id = queue.pop(0)
            j, k, m, d = op_list[op_id]
            if k != next_needed[j]:
                queue.append(op_id)
                continue
            start = max(machine_free[m], job_free[j])
            end = start + d
            machine_free[m] = end
            job_free[j] = end
            next_needed[j] += 1
            schedule.append((j, k, m, start, d, end))

        makespan = max(e for *_, e in schedule) if schedule else 0
        return makespan, schedule

    def _evaluate(self, ind, op_list, earliest_start, due_date, objective="makespan"):
        mk, sched = self._decode(ind, op_list, earliest_start)
        if objective == "makespan":
            return (mk,)
        job_end = defaultdict(int)
        for j, k, m, s, d, e in sched:
            job_end[j] = max(job_end[j], e)
        tard = sum(max(0, job_end[j] - due_date.get(j, 0)) for j in job_end)
        return (tard,)

    # -----------------------------------------------------------
    # Operators
    # -----------------------------------------------------------

    def crossover(self, ind1, ind2, type='order_random_section'):
        match type:
            case 'order_fixed':
                return self.order_fixed_crossover(ind1, ind2)
            case 'random_positions':
                return self.random_positions_crossover(ind1, ind2)
            case 'order_random_section':
                return self.order_random_section_crossover(ind1, ind2)
            case _:
                raise ValueError(f"Unbekannter Crossover-Typ: {type}")

    def order_fixed_crossover(self, ind1, ind2):
        # Mittelteil vom ersten Elternteil wird übernommen, Rest aufgefüllt
        size = len(ind1)
        positions = list(range(size // 4, 3 * size // 4))
        return self._fill_crossover(ind1, ind2, positions)

    def random_positions_crossover(self, ind1, ind2):
        # Zufällige Positionen vom ersten Elternteil werden übernommen, Rest aufgefüllt
        size = len(ind1)
        num_positions = random.randint(size // 4, size // 2)
        positions = random.sample(range(size), num_positions)
        return self._fill_crossover(ind1, ind2, positions)

    def order_random_section_crossover(self, ind1, ind2):
        # Klassischer Order Crossover (OX) – zufälliger Abschnitt übernommen
        size = len(ind1)
        start, end = sorted(random.sample(range(size), 2))
        positions = list(range(start, end))
        return self._fill_crossover(ind1, ind2, positions)

    def _fill_crossover(self, ind1, ind2, positions):
        # Hilfsfunktion, die das Auffüllen beider Kinder übernimmt
        size = len(ind1)
        child1 = [None] * size
        child2 = [None] * size

        for pos in positions:
            child1[pos] = ind1[pos]
            child2[pos] = ind2[pos]

        def fill_missing(child, parent):
            needed_counts = {gene: parent.count(gene) for gene in set(parent)}
            current_counts = {gene: child.count(gene) for gene in set(parent)}

            fill_list = []
            for gene in parent:
                if current_counts[gene] < needed_counts[gene]:
                    fill_list.append(gene)
                    current_counts[gene] += 1

            fill_index = 0
            for i in range(size):
                if child[i] is None:
                    child[i] = fill_list[fill_index]
                    fill_index += 1

            return child

        filled1 = fill_missing(child1, ind2)
        filled2 = fill_missing(child2, ind1)

        ind1[:] = filled1
        ind2[:] = filled2
        return ind1, ind2

    def mutate(self, ind, type='simple_swap'):
        match type:
            case 'simple_swap':
                return self.swap_mutation(ind)
            case 'inversion':
                return self.inversion_mutation(ind)
            case 'scramble':
                return self.scramble_mutation(ind)
            case _:
                raise ValueError(f"Unbekannter Mutation-Typ: {type}")

    def swap_mutation(self, ind, count=1):
        # Vertauscht zufällig zwei Gene
        for _ in range(count):
            i = random.randint(0, len(ind) - 1)
            j = random.randint(0, len(ind) - 1)
            ind[i], ind[j] = ind[j], ind[i]
        return ind

    def inversion_mutation(self, ind):
        # Wählt einen zufälligen Abschnitt und kehrt dessen Reihenfolge um
        a = random.randint(0, len(ind) - 1)
        b = random.randint(0, len(ind) - 1)
        while a == b:
            b = random.randint(0, len(ind) - 1)
        if a < b:
            start = a
            end = b
        else:
            start = b
            end = a

        ind[start:end] = reversed(ind[start:end])
        return ind

    def scramble_mutation(self, ind):
        # Mischt zufällig einen Teilabschnitt der Sequenz
        a = random.randint(0, len(ind) - 1)
        b = random.randint(0, len(ind) - 1)
        while a == b:
            b = random.randint(0, len(ind) - 1)
        if a < b:
            start = a
            end = b
        else:
            start = b
            end = a

        segment = ind[start:end]
        random.shuffle(segment)
        ind[start:end] = segment
        return ind
    # -----------------------------------------------------------
    # GA Solver
    # -----------------------------------------------------------

    def _log_generation_info(self, gen, pop, objective):
        # Fitness-Werte extrahieren
        values = [ind.fitness.values[0] for ind in pop]

        best_val = min(values)
        avg_val = sum(values) / len(values)
        worst_val = max(values)

        # Bestes Individuum
        best_ind = tools.selBest(pop, k=1)[0]

        self.logger.info(
            f"Generation {gen:03d} | "
            f"Objective={objective} | "
            f"Best={best_val:.2f} | "
            f"Avg={avg_val:.2f} | "
            f"Worst={worst_val:.2f} | "
            # f"Best Chromosome={best_ind}"
        )

    def solve_model(self,
                    objective: str = "makespan",
                    pop_size: int = 80,
                    ngen: int = 120,
                    cxpb: float = 0.85,
                    mutpb: float = 0.2,
                    seed: int = 0,
                    tournament: int = 3,
                    migration_interval=10,       
                    migration_queue=None,        
                    migration_size=2):

        random.seed(seed)
        jobs_ops, earliest_start, due_date, _ = self._extract_problem()
        op_list = self._build_operation_index(jobs_ops)
        n_ops = len(op_list)

        if "FitnessMin" not in creator.__dict__:
            creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
        if "Individual" not in creator.__dict__:
            creator.create("Individual", list, fitness=creator.FitnessMin)

        toolbox = base.Toolbox()

        if self.multiprocessing:
            pool = multiprocessing.Pool()
            # ersetzt die serielle map-Funktion
            toolbox.register("map", pool.map)
        else:
            toolbox.register("map", map)

        def _init_individual():
            perm = list(range(n_ops))
            random.shuffle(perm)
            return creator.Individual(perm)

        def _eval(ind):
            return self._evaluate(ind, op_list, earliest_start, due_date, objective)

        toolbox.register("individual", _init_individual)
        toolbox.register("population", tools.initRepeat,
                         list, toolbox.individual)
        toolbox.register("evaluate", _eval)
        toolbox.register("mate", self.crossover, type='order_random_section')
        toolbox.register("mutate", self.mutate, type='inversion')
        
        toolbox.register("select", tools.selTournament, tournsize=tournament)
        toolbox.register("map", map)

        # -----------------------------
        # Eigener GA-Loop statt eaSimple
        # -----------------------------
        pop = toolbox.population(n=pop_size)
        self._population = pop

        # Initial evaluate
        for ind in pop:
            ind.fitness.values = toolbox.evaluate(ind)

        if self.verbose is True:
            self._log_generation_info(0, pop, objective)

        for gen in range(1, ngen + 1):
            # Select & Clone
            offspring = toolbox.select(pop, len(pop))
            offspring = list(map(toolbox.clone, offspring))

            # Crossover
            for i in range(1, len(offspring), 2):
                if random.random() < cxpb:
                    toolbox.mate(offspring[i - 1], offspring[i])
                    del offspring[i - 1].fitness.values
                    del offspring[i].fitness.values

            # Mutation
            for mutant in offspring:
                if random.random() < mutpb:
                    toolbox.mutate(mutant)
                    del mutant.fitness.values

            # Evaluate new individuals
            new_individuals = [
                ind for ind in offspring if not ind.fitness.valid]
            for ind in new_individuals:
                ind.fitness.values = toolbox.evaluate(ind)

            pop[:] = offspring


            # -----------------------------
            # Migration (falls Queue übergeben)
            # -----------------------------
            if migration_queue is not None and gen % migration_interval == 0:
                # Beste k Individuen als Migranten auswählen
                migrants = tools.selBest(pop, migration_size)
                migration_queue.put((self.schedule_start, migrants))  # sende an Queue

                # Empfange Migranten von anderen Inseln
                try:
                    while True:
                        sender_id, incoming = migration_queue.get_nowait()
                        if sender_id != self.schedule_start:
                            pop.extend(toolbox.clone(ind) for ind in incoming)
                except Exception:
                    pass

                # Pop wieder auf ursprüngliche Populationsgröße reduzieren
                pop[:] = tools.selBest(pop, pop_size)

            # -----------------------------
            # Log der aktuellen Generation
            # -----------------------------

            if self.verbose is True:
                self._log_generation_info(gen, pop, objective)

        # -----------------------------
        # Bestes Ergebnis
        # -----------------------------
        best = tools.selBest(pop, k=1)[0]
        self.best_value, self.best_schedule = self._decode(
            best, op_list, earliest_start)
        self.best_individual = best
        self.model_completed = True

        self._log_generation_info(gen, pop, objective)

        if self.multiprocessing:
            # Pool sauber schließen
            pool.close()
            pool.join()

    # -----------------------------------------------------------
    # Ergebnisse
    # -----------------------------------------------------------

    def get_schedule(self) -> Optional[LiveJobCollection]:
        if not self.model_completed:
            self.logger.warning("Model not solved yet.")
            return None

        sched_collection = LiveJobCollection()
        for j, k, m, s, d, e in self.best_schedule:
            # Hole originale Operation aus jobs_collection
            job = self.jobs_collection[j]
            operation = job.operations[k]
            sched_collection.add_operation_instance(
                op=operation, new_start=s, new_end=e)
        return sched_collection

    def get_solver_info(self) -> dict:
        if not self.model_completed:
            return {"access_fault": "Model is not complete!"}
        return {"objective_value": self.best_value}
    
    def get_best_individuals(self, k=1):
        if not self.model_completed:
            self.logger.warning("Model not solved yet.")
            return []
        
        # Wir brauchen die Population: wir müssen sie speichern
        # Füge self._population in solve_model hinzu
        return tools.selBest(self._population, k)
    

#==============================================================================
# Island Model


from multiprocessing import Manager
import copy

def island_worker(
    island_id,
    migration_queue,
    jobs_collection,
    logger_name,
    schedule_start,
    pop_size,
    ngen,
    cxpb,
    mutpb,
    seed,
    tournament,
    migration_interval,
    migration_size,
):

    logger = Logger(name=f"{logger_name}_island_{island_id}", log_file=f"{logger_name}_island_{island_id}.log")
    solver = Solver(jobs_collection=jobs_collection, logger=logger, schedule_start=schedule_start, multiprocessing=False)
    
    n_ops = len(solver.jobs_collection.values())  # optional für init
    
    # GA laufen lassen
    solver.solve_model(
        objective="tardiness",
        pop_size=pop_size,
        ngen=ngen,
        cxpb=cxpb,
        mutpb=mutpb,
        seed=seed,
        tournament=tournament,
        migration_queue=migration_queue,
        migration_interval=migration_interval,
        migration_size=migration_size
    )
    
    # Beste Individuen für Migration zurückgeben
    best_individuals = solver.get_best_individuals(k=migration_size)
    return solver.get_schedule(), best_individuals, solver.best_value


from multiprocessing import Pool, Manager

class ParallelIslandSolver:
    def __init__(self, jobs_collection,logger_name, schedule_start, n_islands=4):
        self.jobs_collection = jobs_collection
        self.logger_name = logger_name
        self.schedule_start = schedule_start
        self.n_islands = n_islands

    def solve(
        self,
        objective="tardiness",
        pop_size=80,
        ngen=50,
        cxpb=0.85,
        mutpb=0.2,
        tournament=3,
        seed_start=1,
        migration_interval=10,
        migration_size=2,
    ):
        manager = Manager()
        migration_queue = manager.Queue()

        # Pool erstellen
        with Pool(processes=self.n_islands) as pool:
            tasks = []
            for island_id in range(self.n_islands):
                tasks.append((
                    island_id,
                    migration_queue,
                    self.jobs_collection,
                    self.logger_name,
                    self.schedule_start,
                    pop_size,
                    ngen,
                    cxpb,
                    mutpb,
                    seed_start + island_id,
                    tournament,
                    migration_interval,
                    migration_size,
                ))

            results = pool.starmap(island_worker, tasks)

        # Beste Insel wählen
        best_schedule, _, _ = min(results, key=lambda r: r[2])  # nach best_value
        return best_schedule
