from deap import tools
import matplotlib.pyplot as plt


def report(population, gen):
    best = tools.selBest(population, 1)[0]
    print(f"[Gen {gen}] Best makespan: {best.fitness.values[0]:.2f}")


def plot_gantt(gantt_data, n_machines):
    colors = plt.cm.tab20.colors
    fig, ax = plt.subplots(figsize=(10, n_machines))

    for job, op, machine, start, end in gantt_data:
        ax.barh(machine, end - start, left=start, height=0.8,
                color=colors[job % len(colors)], edgecolor='black')
        ax.text(start + (end-start)/2, machine, f'J{job}-O{op}',
                ha='center', va='center', color='white', fontsize=8)

    ax.set_yticks(range(n_machines))
    ax.set_yticklabels([f'Machine {i}' for i in range(n_machines)])
    ax.set_xlabel('Time')
    ax.set_ylabel('Machine')
    ax.set_title('Gantt Diagram')
    plt.show()
