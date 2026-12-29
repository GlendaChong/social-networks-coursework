"""Describe the size and shape of the network (report Table 1)."""
from pathlib import Path

import networkx as nx
import pandas as pd

from build_network import build_network, count_signs
from load_data import load_alliances, load_disputes

RESULTS_FILE = Path(__file__).parent.parent / "results" / "network_properties.csv"


def get_properties(name, graph):
    """Return the basic properties of one network. The signs only matter for the two counts."""
    alliances, disputes = count_signs(graph)
    # Paths only exist between connected states, so use the largest connected part.
    giant = graph.subgraph(max(nx.connected_components(graph), key=len))
    return {
        "network": name,
        "nodes": graph.number_of_nodes(),
        "alliances": alliances,
        "disputes": disputes,
        "density": round(nx.density(graph), 4),
        "giant_component": giant.number_of_nodes(),
        "clustering": round(nx.average_clustering(graph), 3),
        "path_length": round(nx.average_shortest_path_length(giant), 2),
        "diameter": nx.diameter(giant),
        "assortativity": round(nx.degree_assortativity_coefficient(graph), 2),
    }


def print_table(table):
    """Print one row for each property and one column for each network."""
    print(f"{'Property':<18}" + "".join(f"{name:>12}" for name in table["network"]))
    print("-" * 66)
    for column in table.columns[1:]:
        print(f"{column.replace('_', ' ').capitalize():<18}"
              + "".join(f"{value:>12,}" for value in table[column]))


if __name__ == "__main__":
    alliances = load_alliances()
    disputes = load_disputes()

    graphs = {year: build_network(alliances, disputes, year) for year in range(1946, 2013)}
    rows = [get_properties(year, graphs[year]) for year in (1980, 2000, 2012)]
    # Put the yearly networks side by side, so each node is a state in one year.
    all_years = nx.disjoint_union_all(graphs.values())
    rows.append(get_properties("1946-2012", all_years))

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_FILE, index=False)
    print_table(table)
