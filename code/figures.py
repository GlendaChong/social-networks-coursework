"""Draw the figures of the report."""
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from build_network import build_network
from load_data import load_alliances, load_disputes

RESULTS_FOLDER = Path(__file__).parent.parent / "results"
SEED = 123

BLUE = "#257de0"
RED = "#d03b3b"
ORANGE = "#f47230"
PURPLE = "#7a4fb5"
GREY = "#8a8a85"
BLACK = "#191919"


def tidy_axes(ax):
    """Give a chart a light grid and remove the box around it."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c3c2b7")
    ax.tick_params(colors="#666666", labelsize=8.5)
    ax.grid(color="#e7e7e7", lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    """Save a figure in the results folder."""
    fig.savefig(RESULTS_FOLDER / name, dpi=250)
    plt.close(fig)
    print("Saved", name)


# Figure 1: the four types of triangle

def draw_triangle_types():
    corners = [(0.5, 0.86), (0, 0), (1, 0)]  # top, left and right
    # For each side: the two corners it joins, and where to write its sign.
    sides = [(0, 1, 0.09, 0.52), (0, 2, 0.91, 0.52), (1, 2, 0.5, -0.17)]
    triangles = [
        ("+++", "+++\nThree allies\n"),
        ("--+", "+−−\nTwo allies with a\nshared opponent"),
        ("++-", "++−\nTwo allies of one\nstate in dispute"),
        ("---", "−−−\nThree opponents\n"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 1.9))
    for ax, (signs, title) in zip(axes, triangles):
        for sign, (start, end, x, y) in zip(signs, sides):
            line_x = [corners[start][0], corners[end][0]]
            line_y = [corners[start][1], corners[end][1]]
            if sign == "+":
                ax.plot(line_x, line_y, color=BLUE, lw=2.2, zorder=1)
                ax.text(x, y, "+", ha="center", va="center", fontsize=12)
            else:
                ax.plot(line_x, line_y, color=RED, lw=2.2, ls=(0, (3, 1.5)), zorder=1)
                ax.text(x, y, "−", ha="center", va="center", fontsize=12)
        for x, y in corners:
            ax.scatter(x, y, s=130, color="white", edgecolor=BLACK, lw=1, zorder=2)
        ax.set_title(title, fontsize=9)
        ax.set(xlim=(-0.3, 1.3), ylim=(-0.32, 1.02), aspect="equal")
        ax.axis("off")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.70, bottom=0.10, wspace=0.05)
    for x, word in ((0.255, "Balanced"), (0.745, "Unbalanced")):
        fig.text(x, 0.03, word, ha="center", fontsize=10, fontweight="bold")
        fig.add_artist(plt.Line2D([x - 0.21, x + 0.21], [0.115, 0.115], color=GREY, lw=0.8))
    save(fig, "triangle_types.png")


# Figure 2: the same four states in two yearly networks

def draw_yearly_networks(alliances, disputes):
    # For each state: its code, its place, the place of its name and how the name lines up.
    states = {
        "Iran": (630, (0, 0.5), (0, 0.76), "center"),
        "Iraq": (645, (1.35, 1), (1.35, 1.26), "center"),
        "Saudi Arabia": (670, (1.35, 0), (1.13, -0.1), "right"),
        "Jordan": (663, (2.35, 0.5), (2.35, 0.76), "center"),
    }
    places = {code: place for code, place, name_place, align in states.values()}
    dashes = (0, (2.6, 1.4))

    fig, axes = plt.subplots(1, 2, figsize=(5, 1.72))
    for ax, year in zip(axes, (1958, 1980)):
        # Keep only the links between these four states.
        graph = build_network(alliances, disputes, year).subgraph(places)
        for a, b, sign in graph.edges(data="sign"):
            line_x = [places[a][0], places[b][0]]
            line_y = [places[a][1], places[b][1]]
            if sign == 1:
                ax.plot(line_x, line_y, color=BLUE, lw=2, zorder=1)
            else:
                ax.plot(line_x, line_y, color=RED, lw=2, ls=dashes, zorder=1)
        for name, (code, (x, y), (name_x, name_y), align) in states.items():
            ax.scatter(x, y, s=75, color="white", edgecolor=BLACK, lw=1.1, zorder=2)
            ax.text(name_x, name_y, name, ha=align, va="center", fontsize=7)
        ax.set_title(f"Network of {year}", fontsize=8, fontweight="bold", pad=3)
        ax.set(xlim=(-0.45, 2.85), ylim=(-0.25, 1.45))
        ax.axis("off")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.89, bottom=0.13, wspace=0.1)
    fig.add_artist(plt.Line2D([0.5, 0.5], [0.17, 0.97], color="#aaaaaa", lw=0.7))
    legend_lines = [
        plt.Line2D([], [], color=BLUE, lw=2, label="Alliance"),
        plt.Line2D([], [], color=RED, lw=2, ls=dashes, label="Dispute"),
    ]
    fig.legend(handles=legend_lines, loc="lower center", ncol=2, fontsize=7, frameon=False,
               handlelength=2.6, borderaxespad=0.1, columnspacing=2.5)
    save(fig, "yearly_networks.png")


# Figure 3: the network in 1980

def place_states(graph, labelled, width, height):
    """Return a position in inches for every state, with space around the labelled ones."""
    # Start with a spring layout, where linked states pull each other together.
    # Links in large blocs pull less, so that the blocs open out.
    allies = {state: 0 for state in graph}
    for a, b, sign in graph.edges(data="sign"):
        if sign == 1:
            allies[a] += 1
            allies[b] += 1
    springs = nx.Graph()
    springs.add_nodes_from(graph)
    for a, b, sign in graph.edges(data="sign"):
        weight = 1.6 / min(allies[a], allies[b]) if sign == 1 else 0.25
        springs.add_edge(a, b, weight=weight)
    layout = nx.spring_layout(springs, k=2.9 / np.sqrt(len(graph)), iterations=600, seed=SEED)

    # Stretch it to fill the page, with the long side across.
    places = np.array([layout[state] for state in graph])
    spread = places.max(axis=0) - places.min(axis=0)
    if spread[1] > spread[0]:
        places = places[:, ::-1]
        spread = spread[::-1]
    page = np.array([width, height])
    places = (places - places.min(axis=0)) / spread * page

    # The distance each pair needs: more if one or both of the states have a label.
    has_label = np.array([state in labelled for state in graph])
    needed = np.array([0.08, 0.2, 0.34])[has_label[:, None].astype(int) + has_label]
    np.fill_diagonal(needed, 0)
    position = {state: i for i, state in enumerate(graph)}
    disputes = [(position[a], position[b]) for a, b, sign in graph.edges(data="sign") if sign == -1]

    for step in range(1500):
        # Push apart any two states that are too close.
        difference = places[:, None] - places
        distance = np.hypot(difference[..., 0], difference[..., 1])
        push = np.clip(needed - distance, 0, None) / np.maximum(distance, 0.001) / 4
        places = places + (difference * push[..., None]).sum(axis=1)

        # Push labelled states and the dispute lines that aren't theirs apart.
        for a, b in disputes:
            line = places[b] - places[a]
            along = ((places - places[a]) @ line) / (line @ line)
            away = places - places[a] - along[:, None] * line
            distance = np.hypot(away[:, 0], away[:, 1])
            blocking = has_label & (along > 0) & (along < 1) & (distance < 0.19)
            blocking[[a, b]] = False
            push = (0.19 - distance[blocking]) / np.maximum(distance[blocking], 0.001) / 4
            move = away[blocking] * push[:, None]
            places[blocking] += move
            places[[a, b]] -= move.sum(axis=0)  # the line moves the other way

        places = np.clip(places, 0, page)
    return dict(zip(graph, places))


def draw_network(alliances, disputes):
    width, height = 6.5, 4.7
    network = build_network(alliances, disputes, 1980)
    graph = nx.Graph()
    graph.add_nodes_from(sorted(network))  # a fixed order gives the same drawing every time
    graph.add_edges_from(network.edges(data=True))

    allied = [(a, b) for a, b, sign in graph.edges(data="sign") if sign == 1]
    in_dispute = [(a, b) for a, b, sign in graph.edges(data="sign") if sign == -1]
    labelled = {state for pair in in_dispute for state in pair}
    others = [state for state in graph if state not in labelled]
    codes = dict(zip(disputes["ccode"], disputes["stabb"]))
    places = place_states(graph, labelled, width - 0.4, height - 0.4)

    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    nx.draw_networkx_edges(graph, places, allied, edge_color=BLUE, width=0.4, alpha=0.3, ax=ax)
    nx.draw_networkx_edges(graph, places, in_dispute, edge_color=RED, width=1.3, ax=ax)
    nx.draw_networkx_nodes(graph, places, others, node_size=10, node_color="#7d7d7d", ax=ax)
    nx.draw_networkx_nodes(graph, places, sorted(labelled), node_size=250, node_color="white",
                           edgecolors=RED, linewidths=0.9, ax=ax)
    nx.draw_networkx_labels(graph, places, {state: codes[state] for state in labelled},
                            font_size=7.5, ax=ax)
    ax.plot([], [], color=BLUE, lw=1.5, label="Alliance")
    ax.plot([], [], color=RED, lw=1.8, label="Dispute")
    ax.plot([], [], "o", color="#7d7d7d", ms=4, label="State with no dispute")
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(0.99, 0.93), labelspacing=0.8)
    ax.set(xlim=(-0.2, width - 0.2), ylim=(-0.2, height - 0.2))
    ax.axis("off")

    save(fig, "network_1980.png")


# Figure 4: how many links states have in three years

def draw_degrees(alliances, disputes):
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    for year, color, marker in ((1980, BLUE, "o"), (2000, ORANGE, "s"), (2012, PURPLE, "^")):
        graph = build_network(alliances, disputes, year)
        degrees = np.array([degree for state, degree in graph.degree()])
        links = np.unique(degrees)
        shares = [(degrees >= k).mean() for k in links]
        ax.plot(links, shares, color=color, marker=marker, ms=3.5, lw=1.3, label=year)
    tidy_axes(ax)
    ax.set(xscale="log", yscale="log")
    # Write the ticks as ordinary numbers instead of powers of 10.
    ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.set_yticks([0.01, 0.1, 1], ["1%", "10%", "100%"])
    ax.set_xlabel("Number of links, k", fontsize=9)
    ax.set_ylabel("States with at least k links", fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    save(fig, "degree_distribution.png")


# Figure 5: balance against chance in every year

def draw_balance():
    yearly = pd.read_csv(RESULTS_FOLDER / "null_models_yearly.csv")
    fig, ax = plt.subplots(figsize=(6.5, 2.7))

    real = yearly[yearly["model"] == "Signs shuffled"]  # the real share is the same for every model
    ax.plot(real["year"], 100 * real["real_share"], color=BLUE, lw=2, zorder=3, label="Observed")
    for model, color, label in (("Signs shuffled", GREY, "Null model 1: signs shuffled"),
                                ("Degrees kept", ORANGE, "Null model 2: degrees kept")):
        rows = yearly[yearly["model"] == model]
        ax.fill_between(rows["year"], 100 * rows["random_low"], 100 * rows["random_high"],
                        color=color, alpha=0.25, lw=0)
        ax.plot(rows["year"], 100 * rows["random_mean"], color=color, lw=1.3, label=label)

    ax.axvline(1991.5, color="#666666", lw=0.9, ls=(0, (4, 3)))  # the end of the Cold War
    ax.set(xlim=(1945, 2013), ylim=(65, 101))
    ax.set_ylabel("Balanced triangles (%)", fontsize=9)
    tidy_axes(ax)
    # The legend goes above the plot, so that it stays clear of the lines.
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3)
    fig.tight_layout()
    save(fig, "balance_against_chance.png")


# Figure 6: balance and later disputes

def draw_later_disputes():
    table = pd.read_csv(RESULTS_FOLDER / "later_disputes_yearly.csv")
    fig = plt.figure(figsize=(6.5, 2.84))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.45, 1])
    top = fig.add_subplot(grid[0, 0])
    bottom = fig.add_subplot(grid[1, 0])
    right = fig.add_subplot(grid[:, 1])

    top.plot(table["year"], table["score"], color=BLUE, lw=1.5)
    top.set_title("Balance score of the year", fontsize=9, loc="left")
    top.set(ylim=(0.45, 1.05))

    bottom.plot(table["year"], table["next_rate"], color=RED, lw=1.5)
    bottom.set_title("New disputes in the next year, per 100 states", fontsize=9, loc="left")
    bottom.set(ylim=(0, 42))

    right.scatter(table["score"], table["next_rate"], s=16, color=BLACK, alpha=0.75,
                  edgecolor="white", lw=0.5)
    right.set_title("New disputes in the next year,\nper 100 states", fontsize=9, loc="left")
    right.set_xlabel("Balance score", fontsize=9)
    right.set(ylim=(0, 42))

    for ax in (top, bottom, right):
        tidy_axes(ax)
    top.tick_params(labelbottom=False)
    fig.tight_layout()
    save(fig, "later_disputes.png")


if __name__ == "__main__":
    alliances = load_alliances()
    disputes = load_disputes()
    draw_triangle_types()
    draw_yearly_networks(alliances, disputes)
    draw_network(alliances, disputes)
    draw_degrees(alliances, disputes)
    draw_balance()
    draw_later_disputes()
