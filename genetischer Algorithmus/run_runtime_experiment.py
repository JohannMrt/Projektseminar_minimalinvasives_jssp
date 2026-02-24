import time
from ga_scheduler import estimate_best_schedule

start = time.perf_counter()

best, makespan, last_gen = estimate_best_schedule(
    pop_size=50,
    gens=50,
    csv_path="jobshop_10x10.csv",
    test=True
)

elapsed = time.perf_counter() - start

print("ElapsedTime:", elapsed)
