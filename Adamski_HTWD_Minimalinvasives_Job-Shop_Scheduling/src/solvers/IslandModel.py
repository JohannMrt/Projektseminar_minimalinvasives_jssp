from multiprocessing import Manager
import copy

def island_worker(
    island_id,
    migration_queue,
    jobs_collection,
    logger,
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
    from ga_solver import Solver  # dein Solver importieren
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
    def __init__(self, jobs_collection, logger, schedule_start, n_islands=4):
        self.jobs_collection = jobs_collection
        self.logger = logger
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
                    self.logger,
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
