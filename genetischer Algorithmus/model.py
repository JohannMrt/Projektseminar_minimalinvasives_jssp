import numpy as np
import pandas as pd


class JobShopModel:
    def __init__(self, csv_path=None, test=False):
        if csv_path is None:
            raise ValueError("CSV-Pfad darf nicht None sein")

        df = pd.read_csv(csv_path)
        required_cols = {"job", "operation", "machine", "duration"}
        if not required_cols.issubset(df.columns):
            raise ValueError(
                f"CSV muss folgende Spalten enthalten: {required_cols}")

        self.n_jobs = df["job"].max() + 1
        self.n_machines = df["machine"].max() + 1

        n_ops = df["operation"].max() + 1
        self.durations = np.zeros((self.n_jobs, n_ops), dtype=int)
        self.machine_order = np.zeros((self.n_jobs, n_ops), dtype=int)

        for _, row in df.iterrows():
            j, o = int(row["job"]), int(row["operation"])
            self.machine_order[j, o] = int(row["machine"])
            self.durations[j, o] = int(row["duration"])

        if not test:
            self.print_info()

    def print_info(self):
        print("n_jobs:", self.n_jobs)
        print("n_machines:", self.n_machines)
        print("durations:\n", self.durations)
        print("machine_order:\n", self.machine_order)

    def evaluate_schedule_with_times(self, schedule):
        job_time = [0] * self.n_jobs
        machine_schedule = [[] for _ in range(self.n_machines)]
        gantt = []

        for job, op_idx in schedule:
            machine = self.machine_order[job][op_idx]
            duration = self.durations[job][op_idx]
            earliest_job_start = job_time[job]

            start = self.find_earliest_slot(
                machine_schedule[machine],
                earliest_job_start,
                duration
            )
            end = start + duration

            machine_schedule[machine].append((start, end))
            machine_schedule[machine].sort()

            job_time[job] = end
            gantt.append((job, op_idx, machine, start, end))

        makespan = max(
            max((end for start, end in schedule), default=0)
            for schedule in machine_schedule
        )
        return makespan, gantt

    def find_earliest_slot(self, occupied_slots, earliest_start, duration):
        if not occupied_slots:
            return earliest_start

        occupied_slots_sorted = sorted(occupied_slots)

        if earliest_start + duration <= occupied_slots_sorted[0][0]:
            return earliest_start

        for i in range(len(occupied_slots_sorted) - 1):
            gap_start = max(earliest_start, occupied_slots_sorted[i][1])
            gap_end = occupied_slots_sorted[i + 1][0]

            if gap_start + duration <= gap_end:
                return gap_start

        last_end = occupied_slots_sorted[-1][1]
        return max(earliest_start, last_end)
