# Job-Shop Scheduling mit Genetischem Algorithmus

Dieses Projekt löst das **Job-Shop-Scheduling-Problem (JSSP)** mithilfe eines
genetischen Algorithmus (GA), implementiert mit der Python-Bibliothek **DEAP**.
Zusätzlich werden Hyperparameter via **Optuna** optimiert und Laufzeit sowie
Speicherverbrauch systematisch gemessen.

---

## Inhaltsverzeichnis

1. [Projektübersicht](#projektübersicht)
2. [Voraussetzungen](#voraussetzungen)
3. [Projektstruktur](#projektstruktur)
4. [Datei-Dokumentation](#datei-dokumentation)
    - [model.py](#modelpy)
    - [operators.py](#operatorspy)
    - [output.py](#outputpy)
    - [ga_scheduler.py](#ga_schedulerpy)
    - [optuna_tuning.py](#optuna_tuningpy)
    - [runtime_messung.py](#runtime_messungpy)
    - [runtime_messung_mit_speichermessung.py](#runtime_messung_mit_speichermessungpy)
5. [Datenformat](#datenformat)
6. [Verwendung](#verwendung)
7. [Ergebnisse &amp; Ausgabe](#ergebnisse--ausgabe)

---

## Projektübersicht

Das **Job-Shop-Scheduling-Problem** ist ein klassisches Optimierungsproblem:

- Es gibt **n Jobs**, die jeweils aus einer geordneten Folge von **Operationen** bestehen.
- Jede Operation muss auf einer bestimmten **Maschine** ausgeführt werden.
- Ziel: Den **Makespan** (Gesamtfertigstellungszeit aller Jobs) zu **minimieren**.

Das Projekt verwendet einen **permutationsbasierten genetischen Algorithmus**,
bei dem jedes Individuum eine Reihenfolge der Operationen kodiert.

---

## Voraussetzungen

```bash
pip install deap optuna psutil matplotlib pandas numpy
```

| Bibliothek   | Verwendung                                      |
|--------------|-------------------------------------------------|
| `deap`       | Framework für evolutionäre Algorithmen          |
| `optuna`     | Bayesianische Hyperparameter-Optimierung        |
| `psutil`     | Prozess- und Speicherüberwachung                |
| `matplotlib` | Gantt-Diagramm-Visualisierung                   |
| `pandas`     | CSV-Lesen und Ergebnis-Export                   |
| `numpy`      | Numerische Hilfsfunktionen                      |

---

## Projektstruktur

```
├── model.py                               # Datenmodell & Schedule-Bewertung
├── operators.py                           # GA-Operatoren
├── output.py                              # Ausgabe & Visualisierung
├── ga_scheduler.py                        # GA-Hauptschleife
├── optuna_tuning.py                       # Hyperparameter-Optimierung
├── runtime_messung.py                     # Laufzeit-Benchmarking
├── runtime_messung_mit_speichermessung.py # Laufzeit + RAM-Benchmarking
└──jobshop_10x10.csv                       # Beispiel-Probleminstanz (10 Jobs, 10 Maschinen)
```

---

## Datei-Dokumentation

### `model.py`

Definiert das Datenmodell für das Job-Shop-Scheduling-Problem.
Liest eine CSV-Probleminstanz ein und stellt Methoden zur Schedule-Bewertung bereit.

#### Klasse: `JobShopModel`

```python
JobShopModel(csv_path: str)
```

Lädt eine JSSP-Instanz aus einer CSV-Datei.

**Attribute:**

| Attribut      | Typ        | Beschreibung                                      |
|---------------|------------|---------------------------------------------------|
| `n_jobs`      | `int`      | Anzahl der Jobs                                   |
| `n_machines`  | `int`      | Anzahl der Maschinen                              |
| `durations`   | `2D-Array` | Bearbeitungszeiten `[job][operation]`             |
| `machines`    | `2D-Array` | Maschinenzuweisung `[job][operation]`             |

---

#### Methoden

```python
def print_info(self) -> None
```

Gibt eine lesbare Übersicht des geladenen Modells auf der Konsole aus
(Jobanzahl, Maschinenanzahl, Dauern und Maschinenzuweisungen).

---

```python
def find_earliest_slot(
    self,
    machine_timeline: dict,
    job_ready: int,
    duration: int
) -> int
```

Hilfsmethode für die Schedule-Dekodierung.
Findet den **frühestmöglichen Startzeitpunkt** einer Operation unter
Berücksichtigung von:

- Wann die Maschine als nächstes frei ist (`machine_timeline`)
- Wann der vorherige Job-Schritt abgeschlossen ist (`job_ready`)
- Wie lange die Operation dauert (`duration`)

**Returns:** Frühester Startzeitpunkt als `int`.

---

```python
def evaluate_schedule_with_times(
    self,
    schedule: list
) -> tuple[int, list]
```

Bewertet einen gegebenen Schedule vollständig:

- Berechnet Startzeiten für jede Operation
- Berücksichtigt Maschinen- und Job-Reihenfolge-Abhängigkeiten
- Berechnet den Makespan (maximale Endzeit über alle Maschinen)

**Returns:**

- `makespan` (`int`): Gesamtfertigstellungszeit
- `gantt_data` (`list`): Liste von `(job, op, machine, start, end)`-Tupeln

---

### `operators.py`

Enthält alle genetischen Operatoren: Initialisierung, Crossover, Mutation und Evaluation.
Alle Funktionen werden in `ga_scheduler.py` über die DEAP-Toolbox registriert.

#### Initialisierung

```python
def init_individual(model: JobShopModel) -> list
```

Erzeugt ein **zufälliges Individuum** als Permutation der Operationen.
Jede Operation wird durch ihre Job-ID repräsentiert.
Die Häufigkeit jeder Job-ID entspricht der Anzahl der Operationen dieses Jobs.

**Returns:** Permutationsliste (z.B. `[0, 2, 1, 0, 2, 1, ...]`)

---

#### Dekodierung

```python
def decode_schedule(individual: list, model: JobShopModel) -> list
```

Wandelt ein Individuum (Permutation) in einen konkreten, zeitlich geplanten
Schedule um. Die Permutation legt die Bearbeitungsreihenfolge fest;
`model.find_earliest_slot()` weist dabei jeweils den frühestmöglichen
Zeitslot zu.

**Returns:** Liste von `(job, op, machine, start, end)`-Tupeln

---

#### Evaluation

```python
def evaluate(individual: list, model: JobShopModel) -> tuple[float]
```

Fitness-Funktion für DEAP. Dekodiert das Individuum und berechnet den Makespan.
Gibt ein **Tupel** zurück, da DEAP mehrzielige Fitness-Werte als Tupel erwartet.

**Returns:** `(makespan,)` – Tupel mit einem Float (Minimierungsziel)

---

#### Crossover-Operatoren

Alle Crossover-Funktionen verändern `ind1` und `ind2` **in-place** und geben
das modifizierte Paar zurück. DEAP klont die Individuen vor dem Aufruf.

```python
def crossover_order_fixed(ind1: list, ind2: list) -> tuple
```

**Order-Crossover (OX) mit festem Segment:**
Übernimmt einen fixen mittleren Abschnitt von `ind1` und füllt die
verbleibenden Positionen in der Reihenfolge auf, in der die Gene in `ind2`
auftreten.

---

```python
def crossover_random_positions(ind1: list, ind2: list) -> tuple
```

**Crossover mit zufälligen Positionen:**
Wählt zufällige Indizes aus `ind1`; der Rest der Positionen wird in der
Reihenfolge von `ind2` aufgefüllt. Flexibler als OX mit festem Segment.

---

```python
def crossover_order_random_section(ind1: list, ind2: list) -> tuple
```

**Order-Crossover mit zufälligem Abschnitt:**
Klassischer OX-Crossover, bei dem Start und Ende des übertragenen Segments
zufällig gewählt werden.

---

#### Mutations-Operatoren

Alle Mutations-Funktionen verändern das Individuum **in-place** und geben es
als Tupel zurück (DEAP-Konvention).

```python
def mutation_simple_swap(individual: list) -> tuple
```

**Swap-Mutation:** Tauscht zwei zufällig gewählte Positionen im Individuum.
Einfachste und schnellste Mutationsform.

---

```python
def mutation_inversion(individual: list) -> tuple
```

**Inversions-Mutation:** Kehrt einen zufällig gewählten Teilabschnitt
des Individuums um. Erhält alle Gene, verändert aber lokale Reihenfolge
stärker als Swap.

---

```python
def mutation_scramble(individual: list) -> tuple
```

**Scramble-Mutation:** Mischt einen zufällig gewählten Teilabschnitt
des Individuums zufällig durch. Stärkste der drei Mutationsformen,
da die lokale Struktur vollständig zerstört wird.

---

### `output.py`

Stellt Funktionen für die Konsolenausgabe und Visualisierung des Schedules bereit.

#### Funktionen

```python
def report(population: list, gen: int) -> None
```

Gibt den besten Makespan der aktuellen Generation auf der Konsole aus.
Verwendet `deap.tools.selBest()` zum Auffinden des besten Individuums.

**Ausgabeformat:**

```
[Gen 42] Best makespan: 943.00
```

---

```python
def plot_gantt(gantt_data: list, n_machines: int) -> None
```

Zeichnet ein interaktives **Gantt-Diagramm** des besten Schedules mit Matplotlib.

- **Y-Achse:** Maschinen (`Machine 0` bis `Machine n-1`)
- **X-Achse:** Zeit
- **Balken:** Jeder Balken = eine Operation; Farbe = Job-ID
- **Beschriftung:** `JX-OY` (Job X, Operation Y) in der Mitte jedes Balkens
- **Farbschema:** `tab20`-Colormap (bis zu 20 verschiedene Job-Farben)

---

### `ga_scheduler.py`

Kernstück des Projekts. Implementiert den vollständigen genetischen Algorithmus
auf Basis von DEAP.

#### Funktion: `estimate_best_schedule`

```python
def estimate_best_schedule(
    csv_path:        str,
    pop_size:        int,
    n_generations:   int,
    crossover_type:  str,
    cx_prob:         float,
    mutation_type:   str,
    mut_prob:        float,
    tournament_size: int,
    use_test:        bool  = False,
    verbose:         bool  = False,
    seed:            int   = None
) -> tuple
```

**Ablauf:**

1. **Modell laden**
    - Liest `JobShopModel` aus `csv_path`
    - Bei `use_test=True`: Verwendet eine eingebaute kleine Testinstanz

2. **DEAP-Setup**
    - `creator.FitnessMin`: Minimierungsfitness (Makespan ↓)
    - `creator.Individual`: Individuum = Permutationsliste
    - Registrierung der gewählten Crossover- und Mutations-Operatoren
    - Optionale Parallelisierung der Evaluation via `multiprocessing.Pool`

3. **Initialisierung**
    - Erzeugt `pop_size` zufällige Individuen via `operators.init_individual`
    - Evaluiert die gesamte Startpopulation

4. **Evolutionsschleife** (`n_generations` Iterationen)
    - **Selektion:** Turnierselektion mit Größe `tournament_size`
    - **Crossover:** Gewählter Typ mit Wahrscheinlichkeit `cx_prob`
    - **Mutation:** Gewählter Typ mit Wahrscheinlichkeit `mut_prob`
    - **Re-Evaluation:** Nur veränderte Individuen werden neu bewertet
    - **Elitismus:** Bestes Individuum der Vorgänger-Generation bleibt erhalten
    - **Duplikat-Entfernung:** Doppelte Individuen werden durch Mutation
     oder Neuinitialisierung ersetzt

5. **Logging** (wenn `verbose=True`)
    - Bester Makespan pro Generation via `output.report`
    - Gantt-Diagramm nach Abschluss via `output.plot_gantt`

**Parameter:**

| Parameter         | Typ     | Beschreibung                                                        |
|-------------------|---------|---------------------------------------------------------------------|
| `csv_path`        | `str`   | Pfad zur CSV-Problemdatei                                           |
| `pop_size`        | `int`   | Populationsgröße                                                    |
| `n_generations`   | `int`   | Anzahl der Generationen                                             |
| `crossover_type`  | `str`   | `'order_fixed'` / `'random_positions'` / `'order_random_section'`  |
| `cx_prob`         | `float` | Crossover-Wahrscheinlichkeit `[0.0, 1.0]`                          |
| `mutation_type`   | `str`   | `'simple_swap'` / `'inversion'` / `'scramble'`                     |
| `mut_prob`        | `float` | Mutationswahrscheinlichkeit `[0.0, 1.0]`                           |
| `tournament_size` | `int`   | Pool-Größe der Turnierselektion                                     |
| `use_test`        | `bool`  | Testproblem verwenden statt CSV (Standard: `False`)                 |
| `verbose`         | `bool`  | Detaillierte Ausgabe aktivieren (Standard: `False`)                 |
| `seed`            | `int`   | Zufalls-Seed für Reproduzierbarkeit (Standard: `None`)              |

**Returns:** `(best_individual, makespan, last_progress_gen)`

| Rückgabewert        | Typ     | Beschreibung                               |
|---------------------|---------|--------------------------------------------|
| `best_individual`   | `list`  | Bestes gefundenes Individuum (Permutation) |
| `makespan`          | `float` | Bester Makespan                            |
| `last_progress_gen` | `int`   | Generation des letzten Fortschritts        |

---

### `optuna_tuning.py`

Automatische Hyperparameter-Optimierung des GA mit **Optuna** (TPE-Sampler,
Bayesianische Optimierung).

#### Suchraum

| Parameter         | Typ         | Wertebereich                                                       |
|-------------------|-------------|--------------------------------------------------------------------|
| `pop_size`        | Ganzzahl    | z.B. `[20, 500]`                                                   |
| `n_generations`   | Ganzzahl    | z.B. `[50, 1000]`                                                  |
| `tournament_size` | Ganzzahl    | z.B. `[2, 10]`                                                     |
| `crossover_type`  | Kategoriell | `order_fixed`, `random_positions`, `order_random_section`          |
| `cx_prob`         | Float       | `[0.0, 1.0]`                                                       |
| `mutation_type`   | Kategoriell | `simple_swap`, `inversion`, `scramble`                             |
| `mut_prob`        | Float       | `[0.0, 1.0]`                                                       |

#### Ablauf

```python
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=2000)
```

- Pro Trial wird `estimate_best_schedule()` mit den vorgeschlagenen
  Hyperparametern aufgerufen.

- Optuna lernt aus allen bisherigen Trials, um vielversprechende
  Parameterbereiche gezielter zu erkunden.

- Nach 2000 Trials werden die **besten Parameter** und der **beste Makespan**
  ausgegeben.

- Alle Trial-Ergebnisse werden in eine **CSV-Datei** exportiert.

#### Ausgabe

```
Best trial:
  Value (Makespan): 891.0
  Params:
    pop_size:        250
    n_generations:   500
    tournament_size: 4
    crossover_type:  order_random_section
    cx_prob:         0.87
    mutation_type:   inversion
    mut_prob:        0.23
```

#### Anzeigen der 10 besten Trials in DB

```
WITH top_trials AS (
    SELECT
        t.trial_id,
        tv.value
    FROM trials t
    JOIN trial_values tv
        ON tv.trial_id = t.trial_id
    WHERE t.state = 'COMPLETE'
    ORDER BY tv.value ASC
    LIMIT 10
),
param_means AS (
    SELECT
        tp.param_name,
        AVG(tp.param_value) AS mean_param_value
    FROM trial_params tp
    JOIN top_trials tt
        ON tt.trial_id = tp.trial_id
    GROUP BY tp.param_name
)
SELECT
    tt.trial_id,
    tt.value AS objective_value,
    GROUP_CONCAT(
        tp.param_name || '=' || tp.param_value
        || ' (mean=' || ROUND(pm.mean_param_value, 6) || ')',
        ', '
    ) AS parameter_kombination
FROM top_trials tt
JOIN trial_params tp
    ON tp.trial_id = tt.trial_id
JOIN param_means pm
    ON pm.param_name = tp.param_name
GROUP BY
    tt.trial_id,
    tt.value
ORDER BY
    tt.value ASC;
```
---

### `runtime_messung.py`

Systematisches Laufzeit-Benchmarking über alle relevanten Parameter-Kombinationen.

#### Gemessene Parameter-Kombinationen

| Parameter         | Beispielwerte                        |
|-------------------|--------------------------------------|
| Seeds             | Mehrere feste Seeds                  |
| `pop_size`        | z.B. `[50, 100, 200]`               |
| `n_generations`   | z.B. `[100, 200, 500]`              |
| `tournament_size` | z.B. `[2, 4, 7]`                    |
| `crossover_type`  | Alle 3 Typen                         |
| `mutation_type`   | Alle 3 Typen                         |
| `mut_prob`        | z.B. `[0.1, 0.2, 0.3]`             |

#### Ausgabe

Pro Seed eine CSV-Datei `runtime_seedX.csv` mit Spalten:

| Spalte            | Beschreibung                        |
|-------------------|-------------------------------------|
| `pop_size`        | Populationsgröße                    |
| `n_generations`   | Generationenanzahl                  |
| `tournament_size` | Selektionsgröße                     |
| `crossover_type`  | Crossover-Typ                       |
| `mutation_type`   | Mutations-Typ                       |
| `mut_prob`        | Mutationswahrscheinlichkeit         |
| `makespan`        | Bester gefundener Makespan          |
| `elapsed_time`    | Laufzeit in Sekunden                |

---

### `runtime_messung_mit_speichermessung.py`

Erweiterung von `runtime_messung.py` um **paralleles RAM-Monitoring**.

#### Architektur

```
Hauptthread                           Monitor-Thread
────────────────────────────          ──────────────────────────────────
estimate_best_schedule() läuft   ←→  Liest alle X ms den RSS-Speicher
                                      via psutil.Process.memory_info().rss
                                      Schreibt in gemeinsame memory_log-Liste
                                      Stoppt via threading.Event
```

#### Hilfsfunktion: `monitor_memory`

```python
def monitor_memory(
    pid:        int,
    interval:   float,
    memory_log: list,
    stop_event: threading.Event
) -> None
```

| Parameter    | Beschreibung                                           |
|--------------|--------------------------------------------------------|
| `pid`        | Prozess-ID (`os.getpid()`)                             |
| `interval`   | Messintervall in Sekunden                              |
| `memory_log` | Gemeinsame Liste für Messwerte (thread-sicheres Append)|
| `stop_event` | `threading.Event` zum Stoppen des Monitor-Threads      |

#### Ausgabe-CSV

| Spalte               | Beschreibung                           |
|----------------------|----------------------------------------|
| `pop_size`           | Populationsgröße                       |
| `n_generations`      | Generationenanzahl                     |
| `selection_method`   | Turniergröße                           |
| `crossover_type`     | Crossover-Typ                          |
| `mutation_type`      | Mutations-Typ                          |
| `mut_prob`           | Mutationswahrscheinlichkeit            |
| `best_makespan`      | Bester gefundener Makespan             |
| `last_progress_gen`  | Generation des letzten Fortschritts    |
| `elapsed_time`       | Laufzeit in Sekunden                   |
| `avg_memory_mb`      | Durchschnittlicher RAM-Verbrauch in MB |
| `peak_memory_mb`     | Maximaler RAM-Verbrauch in MB          |

---

## Datenformat

Die CSV-Problemdateien folgen dem Standard-JSSP-Format (3x3-Problem):

```
job,operation,machine,duration
0,0,0,2
0,1,1,5
0,2,2,4
1,0,1,2
1,1,2,3
1,2,0,5
2,0,2,4
2,1,0,2
2,2,1,3
```

---

## Verwendung

### Einfacher GA-Lauf

```python
from ga_scheduler import estimate_best_schedule

best, makespan, last_gen = estimate_best_schedule(
    csv_path        = "data/jobshop_10x10.csv",
    pop_size        = 200,
    n_generations   = 500,
    crossover_type  = "order_random_section",
    cx_prob         = 0.85,
    mutation_type   = "inversion",
    mut_prob        = 0.2,
    tournament_size = 4,
    verbose         = True,
    seed            = 42
)

print(f"Bester Makespan: {makespan}")
print(f"Letzter Fortschritt in Generation: {last_gen}")
```

### Hyperparameter-Optimierung

```bash
python optuna_tuning.py
```

### Laufzeit-Benchmarking

```bash
python runtime_messung.py
# oder mit Speichermessung:
python runtime_messung_mit_speichermessung.py
```

---

## Ergebnisse &amp; Ausgabe

| Lauf                                    | Ausgabe                                         |
|-----------------------------------------|-------------------------------------------------|
| GA mit `verbose=True`                   | Konsolenlog pro Generation + Gantt-Diagramm     |
| `optuna_tuning.py`                      | Beste Parameter + Ergebnis-CSV                  |
| `runtime_messung.py`                    | `runtime_seedX.csv` pro Seed                    |
| `runtime_messung_mit_speichermessung.py`| Kombinierte CSV mit Zeit + Speicher             |