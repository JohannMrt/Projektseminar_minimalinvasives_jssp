# Job-Shop Scheduling mit Genetischem Algorithmus – Produktionssimulation

In diesem Projekt habe ich den genetischen Algorithmus (GA) zur Lösung
von **Job-Shop-Scheduling-Problemen** im Kontext einer **Produktionssimulation** implementiert.
Die Implementierung unterstützt ein **paralleles Inselmodell** für verteilte Optimierung sowie
automatisierte Experimentdurchführung und Ergebnisauswertung.

---

## Disclaimer

Der Code in diesem Verzeichnis stammt ursprünglich von Herr Konrad Adamski und wurde nur an einzelnen Stellen angepasst beziehungsweise ergänzt. Diese Readme behandelt nur die Dateien, welche im Rahmen des Projektseminars  WS25/26 geändert oder ergänzt wurden.
[HTWD_Minimalinvasives_Job-Shop_Scheduling](https://github.com/konrad-adamski/HTWD_Minimalinvasives_Job-Shop_Scheduling)

---

## Inhaltsverzeichnis

1. [Projektübersicht](#projektübersicht)
2. [Voraussetzungen](#voraussetzungen)
3. [Projektstruktur](#projektstruktur)
4. [Datei-Dokumentation](#datei-dokumentation)
    - [GA_Solver.py](#ga_solverpy)
    - [IslandModel.py](#islandmodelpy)
    - [GA_Experiment_Runner_withoutNotify.py](#ga_experiment_runner_withoutnotifypy)
    - [run_ga_experiment.py](#run_ga_experimentpy)
    - [evaluate_ga_results.py](#evaluate_ga_resultspy)
5. [Verwendung](#verwendung)
6. [Ergebnisse &amp; Ausgabe](#ergebnisse--ausgabe)

---

## Projektübersicht

Das System löst dynamische Job-Shop-Scheduling-Probleme in einer
**schichtbasierten Produktionssimulation**:

- Jobs und Operationen werden aus einer Datenbank geladen
- Pro Schicht wird ein Schedule via GA oder Inselmodell berechnet
- Eine Produktionssimulation läuft auf dem Schedule und liefert Feedback
- Ergebnisse (Makespan, Tardiness, Startabweichungen) werden in CSV-Dateien
  gespeichert und visualisiert

**Zielfunktionen:**

- `makespan` – Minimierung der Gesamtfertigstellungszeit
- `tardiness` – Minimierung der gewichteten Verspätung gegenüber Fälligkeitsterminen

---

## Voraussetzungen

```bash
pip install deap pandas matplotlib multiprocessing
```

| Bibliothek        | Verwendung                                         |
|-------------------|----------------------------------------------------|
| `deap`            | Framework für evolutionäre Algorithmen             |
| `pandas`          | Datenverarbeitung und CSV-Export                   |
| `matplotlib`      | Ergebnisvisualisierung                             |
| `multiprocessing` | Parallelisierung (Inselmodell)                     |
| `threading`       | Paralleles Speichern von CSV-Dateien               |

Außerdem werden interne Module vorausgesetzt:

| Modul                        | Beschreibung                                      |
|------------------------------|---------------------------------------------------|
| `ExperimentQuery`            | Datenbankabfragen für Experimente                 |
| `JobQuery`                   | Datenbankabfragen für Jobs                        |
| `MachineInstanceQuery`       | Datenbankabfragen für Maschineninstanzen          |
| `ProductionSimulation`       | Produktionssimulationslogik                       |
| `LognormalFactorGenerator`   | Lognormale Dauervariation für Simulationsdaten    |
| `LiveJobCollection`          | Datenstruktur für aktive Jobs                     |
| `Logger`                     | Internes Logging-System                           |
| `ExperimentAnalysisQuery`    | Abfragen für die Ergebnisanalyse                  |

---

## Projektstruktur

```

├── run_ga_experiment.py                        # Einstiegspunkt (CLI)
├── evaluate_ga_results.py                      # Auswertung & Visualisierung
├── output/                                     # Generierte CSV- und PNG-Dateien
├── src/ 
    ├── GA_Experiment_Runner_withoutNotify.py   # Experiment-Ausführungslogik
    └── solver/ 
        ├── GA_Solver.py                        # GA-Solver (Klasse Solver)
        └── IslandModel.py                      # Paralleles Inselmodell
                                    
```

---

## Datei-Dokumentation

### `GA_Solver.py`

Implementiert den vollständigen genetischen Algorithmus als objektorientierte
Klasse `Solver`. Unterstützt beide Zielfunktionen (`makespan`, `tardiness`),
Parallelverarbeitung und Migration im Inselmodell.

#### Klasse: `Solver`

```python
Solver(
    jobs_collection:  LiveJobCollection,
    logger:           Logger,
    schedule_start:   int  = 0,
    verbose:          bool = False,
    multiprocessing:  bool = False
)
```

**Attribute:**

| Attribut           | Typ                          | Beschreibung                                   |
|--------------------|------------------------------|------------------------------------------------|
| `jobs_collection`  | `LiveJobCollection`          | Aktive Jobs mit Operationen                    |
| `logger`           | `Logger`                     | Logging-Instanz                                |
| `schedule_start`   | `int`                        | Frühester Startzeitpunkt des Schedules         |
| `verbose`          | `bool`                       | Detaillierte Generationsausgabe                |
| `multiprocessing`  | `bool`                       | Parallele Fitnessberechnung via Pool           |
| `best_value`       | `Optional[int]`              | Bester gefundener Zielwert                     |
| `best_individual`  | `list`                       | Bestes Individuum (Permutation)                |
| `best_schedule`    | `List[Tuple]`                | Bester Schedule als Operationsliste            |
| `model_completed`  | `bool`                       | True nach erfolgreichem `solve_model()`-Aufruf |

---

#### Hilfsmethoden

```python
def _extract_problem(self) -> tuple
```
Extrahiert das Scheduling-Problem aus `jobs_collection`:

- Liest Operationssequenzen, Maschinennamen und Dauern pro Job
- Liest `earliest_start` und `due_date` pro Job
- Gibt `(jobs_ops, earliest_start, due_date, machines)` zurück

---

```python
def _build_operation_index(self, jobs_ops: dict) -> list
```
Baut eine flache Liste aller Operationen auf:

- Jeder Eintrag: `(job_id, op_index, machine, duration)`
- Wird als Grundlage für die Permutationskodierung verwendet

---

```python
def _decode(self, perm: list, op_list: list, earliest_start: dict) -> tuple
```
Dekodiert eine Permutation in einen konkreten Schedule:

- Respektiert Job-Reihenfolge-Abhängigkeiten (Operation k nur nach k-1)
- Weist frühestmögliche Startzeiten auf Maschinen zu
- Berücksichtigt `earliest_start` pro Job

**Returns:** `(makespan, schedule)` wobei schedule eine Liste von
`(job, op, machine, start, duration, end)`-Tupeln ist.

---

```python
def _evaluate(
    self,
    ind:            list,
    op_list:        list,
    earliest_start: dict,
    due_date:       dict,
    objective:      str = "makespan"
) -> tuple
```
Fitness-Funktion für DEAP:

- `objective="makespan"`: Gibt `(makespan,)` zurück
- `objective="tardiness"`: Berechnet Summe der Verspätungen

---

#### Crossover-Operatoren

```python
def crossover(self, ind1: list, ind2: list, type: str = 'order_random_section') -> tuple
```
Dispatcher-Methode für alle Crossover-Typen:

| Typ                    | Methode                          | Beschreibung                                        |
|------------------------|----------------------------------|-----------------------------------------------------|
| `order_fixed`          | `order_fixed_crossover`          | Fixer Mittelabschnitt (1/4 bis 3/4) von `ind1`     |
| `random_positions`     | `random_positions_crossover`     | Zufällige Anzahl zufälliger Positionen              |
| `order_random_section` | `order_random_section_crossover` | Klassischer OX mit zufälligem Start/Ende-Abschnitt |

```python
def _fill_crossover(self, ind1: list, ind2: list, positions: list) -> tuple
```
Interne Hilfsfunktion für alle Crossover-Varianten:

- Übernimmt Gene an `positions` vom jeweiligen Elternteil
- Füllt fehlende Gene in der Reihenfolge des anderen Elternteils auf
- Stellt sicher, dass die Genhäufigkeit erhalten bleibt (Multiset-Semantik)
- Modifiziert `ind1` und `ind2` **in-place**

---

#### Mutations-Operatoren

```python
def mutate(self, ind: list, type: str = 'simple_swap') -> list
```
Dispatcher-Methode für alle Mutations-Typen:

| Typ           | Methode               | Beschreibung                                           |
|---------------|-----------------------|--------------------------------------------------------|
| `simple_swap` | `swap_mutation`       | Tauscht zwei zufällige Gene                            |
| `inversion`   | `inversion_mutation`  | Kehrt einen zufälligen Teilabschnitt um                |
| `scramble`    | `scramble_mutation`   | Mischt einen zufälligen Teilabschnitt zufällig durch   |

---

#### Hauptmethode: `solve_model`

```python
def solve_model(
    self,
    objective:          str   = "makespan",
    pop_size:           int   = 80,
    ngen:               int   = 120,
    cxpb:               float = 0.85,
    mutpb:              float = 0.2,
    seed:               int   = 0,
    tournament:         int   = 3,
    migration_interval: int   = 10,
    migration_queue:    Queue = None,
    migration_size:     int   = 2
) -> None
```

**Ablauf:**

1. **Problem extrahieren** via `_extract_problem()` und `_build_operation_index()`
2. **DEAP-Setup**
    - `creator.FitnessMin` (Minimierung)
    - `creator.Individual` (Permutationsliste)
    - Crossover: `order_random_section` (Standard)
    - Mutation: `inversion` (Standard)
    - Selektion: Turnierselektion
3. **Initialisierung** – `pop_size` zufällige Permutationen, vollständig evaluiert
4. **Evolutionsschleife** (`ngen` Generationen)
    - Selektion → Crossover (Wahrsch. `cxpb`) → Mutation (Wahrsch. `mutpb`)
    - Re-Evaluation nur invalider Individuen
    - **Migration** (falls `migration_queue` übergeben):
    - Alle `migration_interval` Generationen: Beste `migration_size` Individuen
       in Queue schieben und Migranten von anderen Inseln empfangen

     - Population wird auf `pop_size` reduziert (Best-of-merged)
5. **Logging** pro Generation (wenn `verbose=True`): Best / Avg / Worst
6. **Ergebnis** – Bestes Individuum via `_decode()` in finalen Schedule umwandeln

**Parameter:**

| Parameter            | Typ     | Beschreibung                                              |
|----------------------|---------|-----------------------------------------------------------|
| `objective`          | `str`   | `'makespan'` oder `'tardiness'`                           |
| `pop_size`           | `int`   | Populationsgröße                                          |
| `ngen`               | `int`   | Anzahl der Generationen                                   |
| `cxpb`               | `float` | Crossover-Wahrscheinlichkeit `[0.0, 1.0]`                |
| `mutpb`              | `float` | Mutationswahrscheinlichkeit `[0.0, 1.0]`                 |
| `seed`               | `int`   | Zufalls-Seed                                              |
| `tournament`         | `int`   | Turniergröße                                              |
| `migration_interval` | `int`   | Migrationsintervall in Generationen                       |
| `migration_queue`    | `Queue` | Multiprocessing-Queue für Inselmodell (`None` = kein)     |
| `migration_size`     | `int`   | Anzahl migrierender Individuen pro Intervall              |

---

#### Ergebnismethoden

```python
def get_schedule(self) -> Optional[LiveJobCollection]
```
Gibt den besten Schedule als `LiveJobCollection` zurück.
Setzt Startzeiten und Endzeiten der Operationen aus `best_schedule`.
Gibt `None` zurück, wenn `solve_model()` noch nicht aufgerufen wurde.

---

```python
def get_solver_info(self) -> dict
```
Gibt Metainformationen über das Ergebnis zurück:
```python
{"objective_value": 1234}
# oder bei Fehler:
{"access_fault": "Model is not complete!"}
```

---

### `IslandModel.py`

Implementiert ein **paralleles Inselmodell** für den GA-Solver.
Mehrere GA-Instanzen (Inseln) laufen parallel und tauschen über eine
gemeinsame Queue periodisch Individuen aus.

#### Funktion: `island_worker`

```python
def island_worker(
    island_id:          int,
    migration_queue:    Queue,
    jobs_collection:    LiveJobCollection,
    logger:             Logger,
    schedule_start:     int,
    pop_size:           int,
    ngen:               int,
    cxpb:               float,
    mutpb:              float,
    seed:               int,
    tournament:         int,
    migration_interval: int,
    migration_size:     int
) -> tuple
```

Wird als separater Prozess ausgeführt (via `multiprocessing.Pool`):

- Erstellt eine eigene `Solver`-Instanz
- Führt `solve_model()` mit der übergebenen `migration_queue` aus
- Migration ermöglicht Austausch zwischen den parallelen Inseln

**Returns:** `(best_schedule, best_individuals, best_value)`

---

#### Klasse: `ParallelIslandSolver`

```python
ParallelIslandSolver(
    jobs_collection: LiveJobCollection,
    logger:          Logger,
    schedule_start:  int = 0,
    n_islands:       int = 4
)
```

Orchestriert mehrere `island_worker`-Prozesse parallel.

**Attribute:**

| Attribut          | Typ                 | Beschreibung                            |
|-------------------|---------------------|-----------------------------------------|
| `jobs_collection` | `LiveJobCollection` | Aktive Jobs                             |
| `logger`          | `Logger`            | Logging-Instanz                         |
| `schedule_start`  | `int`               | Frühester Startzeitpunkt                |
| `n_islands`       | `int`               | Anzahl paralleler Inseln (Prozesse)     |

---

```python
def solve(
    self,
    objective:          str   = "tardiness",
    pop_size:           int   = 80,
    ngen:               int   = 120,
    cxpb:               float = 0.85,
    mutpb:              float = 0.2,
    tournament:         int   = 3,
    seed_start:         int   = 0,
    migration_interval: int   = 10,
    migration_size:     int   = 2
) -> list
```

**Ablauf:**

1. Erstellt einen `multiprocessing.Pool` mit `n_islands` Prozessen
2. Jede Insel erhält einen eigenen Seed (`seed_start + island_id`)
3. Alle Inseln teilen sich eine gemeinsame `migration_queue`
4. `pool.starmap(island_worker, tasks)` führt alle Inseln parallel aus
5. Bestes Ergebnis über alle Inseln wird ausgewählt und zurückgegeben

**Returns:** Bester Schedule (Liste von Operation-Tupeln) über alle Inseln

---

### `GA_Experiment_Runner_withoutNotify.py`

Orchestriert die vollständige schichtbasierte Experimentausführung.
Lädt Jobs und Maschinen aus der Datenbank, plant Schicht für Schicht
und speichert alle Ergebnisse.

#### Funktion: `run_experiment`

```python
def run_experiment(
    experiment_id:      int,
    shift_length:       int,
    total_shift_number: int,
    ...
) -> None
```

**Ablauf pro Experiment:**

1. **Konfiguration laden**
    - Experiment-Konfiguration via `ExperimentQuery`
    - Jobs via `JobQuery` mit Filtern (Maschinen, Dauern, Übergangszeiten)
    - Maschineninstanzen via `MachineInstanceQuery`
    - Lognormale Dauervariation via `LognormalFactorGenerator`

2. **Schichtschleife** (`total_shift_number` Iterationen)

   Für jede Schicht:

- **Job-Vorbereitung:** Subset aktiver Jobs für die aktuelle Schicht
- **Scheduling:**
- Standard: `Solver.solve_model()` mit Zielfunktion `"tardiness"`
- Optional: `ParallelIslandSolver.solve()` für parallele Optimierung
- **Schedule speichern:** Ergebnis in Datenbank/Datei persistieren
- **Simulation:** `ProductionSimulation` für aktuelle Schicht ausführen
- **Feedback sammeln:** Aktive und wartende Operationen für nächste Schicht

3. **Abschluss**
    - Gesamte Simulationsergebnisse speichern
    - Gesamtlaufzeit loggen

---

### `run_ga_experiment.py`

Einstiegspunkt für die Experimentausführung via Kommandozeile.

#### Funktionen

```python
def config_experiment(
    source_name:                 str,
    absolute_lateness_ratio:     float,
    inner_tardiness_ratio:       float,
    max_bottleneck_utilization:  float,
    sim_sigma:                   float
) -> int
```
Legt ein neues Experiment in der Datenbank an.
**Returns:** Eindeutige `experiment_id`

---

```python
def save_csv(df: pd.DataFrame, path: str) -> None
```
Hilfsfunktion für paralleles Speichern von DataFrames als CSV.
Wird via `ThreadPoolExecutor` aufgerufen.

---

#### CLI-Parameter

```bash
python run_ga_experiment.py [--util U] [--lateness_ratio L]
                             [--tardiness_ratio T] [--sim_sigma S]
                             [--shifts N]
```

| Argument            | Beschreibung                                    |
|---------------------|-------------------------------------------------|
| `--util`            | Maximale Engpassauslastung                      |
| `--lateness_ratio`  | Anteil absoluter Verspätung                     |
| `--tardiness_ratio` | Anteil innerer Verspätung                       |
| `--sim_sigma`       | Sigma-Parameter für Lognormal-Dauervariation    |
| `--shifts`          | Anzahl der Schichten                            |

#### Ablauf (Main-Block)

1. Argument-Parsing via `argparse`
2. `config_experiment()` → `experiment_id`
3. Logger initialisieren (Name basiert auf `--util`)
4. `run_experiment()` ausführen
5. Daten via `ExperimentAnalysisQuery` abrufen
6. DataFrames erstellen:
    - Experiment-Ergebnisse
    - Schedules
    - Job-Metriken (`jobs_metrics_from_operations_df`)
    - Startabweichungen (`mean_start_deviation_per_shift_df`)
7. Alle CSVs **parallel** speichern via `ThreadPoolExecutor`
8. Abschluss loggen

#### Ausgabedateien

| Datei                                   | Inhalt                              |
|-----------------------------------------|-------------------------------------|
| `output/minimalinvasive_experiments_*.csv` | Experiment-Ergebnisse            |
| `output/schedules_*.csv`                | Geplante Schedules                  |
| `output/metrics_*.csv`                  | Job-Metriken                        |
| `output/deviations_*.csv`               | Mittlere Startabweichungen          |

---

### `evaluate_ga_results.py`

Liest die aktuellsten Experiment-Ergebnisse aus dem `output/`-Verzeichnis
und erzeugt eine kombinierte Visualisierung.

#### Funktion: `plot_and_save_last_experiment`

```python
def plot_and_save_last_experiment(output_dir: str = "output") -> None
```

**Ablauf:**

1. **Dateien suchen** – Findet alle `minimalinvasive_experiments_*.csv`-Dateien
   im `output_dir` via Glob

2. **Neueste Datei** – Wählt die zuletzt modifizierte Experiment-Datei
   und die zugehörige Schedule-Datei aus

3. **Daten laden** – Liest Experiment- und Schedule-CSV in DataFrames
4. **Metriken berechnen:**
    - `jobs_metrics_from_operations_df()` – Job-Ebene-Metriken
    - `mean_start_deviation_per_shift_df()` – Mittlere Startabweichung pro Schicht
5. **Filtern** – Nur Experimente mit Daten in beiden DataFrames
6. **Plot erzeugen** – Für das letzte gültige Experiment:
    - `make_combined_figure_startdeviation_tardiness_earliness()`
    - Kombinierte Darstellung von Startabweichung, Tardiness und Earliness
7. **Speichern** – PNG im `output/`-Verzeichnis,
   Dateiname: `experiment_{experiment_id}.png`

---

## Verwendung

### Experiment via CLI starten

```bash
python run_ga_experiment.py \
  --util 0.85 \
  --lateness_ratio 0.3 \
  --tardiness_ratio 0.5 \
  --sim_sigma 0.2 \
  --shifts 10
```

### Solver direkt verwenden

```python
from GA_Solver import Solver
from src.logger import Logger
from src.data import LiveJobCollection

jobs = LiveJobCollection()  # Jobs befüllen ...
logger = Logger("experiment")

solver = Solver(jobs_collection=jobs, logger=logger, verbose=True)
solver.solve_model(
    objective   = "tardiness",
    pop_size    = 100,
    ngen        = 200,
    cxpb        = 0.85,
    mutpb       = 0.2,
    tournament  = 3,
    seed        = 42
)

schedule = solver.get_schedule()
info = solver.get_solver_info()
print(f"Bester Zielwert: {info['objective_value']}")
```

### Paralleles Inselmodell verwenden

```python
from IslandModel import ParallelIslandSolver

island_solver = ParallelIslandSolver(
    jobs_collection = jobs,
    logger          = logger,
    schedule_start  = 0,
    n_islands       = 4
)

best_schedule = island_solver.solve(
    objective          = "tardiness",
    pop_size           = 80,
    ngen               = 120,
    migration_interval = 10,
    migration_size     = 2
)
```

### Ergebnisse auswerten

```bash
python evaluate_ga_results.py
```

---

## Ergebnisse &amp; Ausgabe

| Komponente                  | Ausgabe                                              |
|-----------------------------|------------------------------------------------------|
| `run_ga_experiment.py`      | 4 CSV-Dateien im `output/`-Verzeichnis               |
| `evaluate_ga_results.py`    | PNG-Plot (Startabweichung, Tardiness, Earliness)     |
| `Solver` (verbose)          | Konsolenlog: Best / Avg / Worst pro Generation       |
| `ParallelIslandSolver`      | Bester Schedule über alle Inseln                     |

### Beispiel-Konsolenausgabe (`verbose=True`)

```
Generation 000 | Objective=tardiness | Best=1240.00 | Avg=3892.50 | Worst=7610.00
Generation 001 | Objective=tardiness | Best=1105.00 | Avg=3201.00 | Worst=6890.00
...
Generation 120 | Objective=tardiness | Best=342.00  | Avg=891.30  | Worst=2100.00
```