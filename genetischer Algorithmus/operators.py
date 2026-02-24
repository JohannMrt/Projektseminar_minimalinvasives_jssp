import random
from deap import tools


def init_individual(ind_cls, model):
    jobs = list(range(model.n_jobs))
    n_ops_per_job = model.machine_order.shape[1]
    job_sequence = []
    for j in jobs:
        for _ in range(n_ops_per_job):
            job_sequence.append(j)

    random.shuffle(job_sequence)
    return ind_cls(job_sequence)


def decode_schedule(individual, model):
    op_counter = {j: 0 for j in range(model.n_jobs)}
    schedule = []
    for job in individual:
        op_idx = op_counter[job]
        schedule.append((job, op_idx))
        op_counter[job] += 1
    return schedule


def evaluate(individual, model):
    schedule = decode_schedule(individual, model)
    makespan, _ = model.evaluate_schedule_with_times(schedule)
    return (makespan,)


def crossover(ind1, ind2, type='order_fixed'):
    match type:
        case 'order_fixed':
            return order_fixed_crossover(ind1, ind2)
        case 'random_positions':
            return random_positions_crossover(ind1, ind2)
        case 'order_random_section':
            return order_random_section_crossover(ind1, ind2)
        case _:
            raise ValueError(f"Unbekannter Crossover-Typ: {type}")


def order_fixed_crossover(ind1, ind2):
    # Mittelteil vom ersten Elternteil wird übernommen, Rest aufgefüllt
    size = len(ind1)
    positions = list(range(size // 4, 3 * size // 4))
    return _fill_crossover(ind1, ind2, positions)


def random_positions_crossover(ind1, ind2):
    # Zufällige Positionen vom ersten Elternteil werden übernommen, Rest aufgefüllt
    size = len(ind1)
    num_positions = random.randint(size // 4, size // 2)
    positions = random.sample(range(size), num_positions)
    return _fill_crossover(ind1, ind2, positions)


def order_random_section_crossover(ind1, ind2):
    # Klassischer Order Crossover (OX) – zufälliger Abschnitt übernommen
    size = len(ind1)
    start, end = sorted(random.sample(range(size), 2))
    positions = list(range(start, end))
    return _fill_crossover(ind1, ind2, positions)


def _fill_crossover(ind1, ind2, positions):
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


def mutate(ind, type='simple_swap'):
    match type:
        case 'simple_swap':
            return swap_mutation(ind)
        case 'inversion':
            return inversion_mutation(ind)
        case 'scramble':
            return scramble_mutation(ind)
        case _:
            raise ValueError(f"Unbekannter Mutation-Typ: {type}")


def swap_mutation(ind, count=1):
    # Vertauscht zufällig zwei Gene
    for _ in range(count):
        i = random.randint(0, len(ind) - 1)
        j = random.randint(0, len(ind) - 1)
        ind[i], ind[j] = ind[j], ind[i]
    return ind


def inversion_mutation(ind):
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


def scramble_mutation(ind):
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
