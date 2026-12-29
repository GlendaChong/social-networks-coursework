"""Count the four types of triangle in a signed network and the share that is balanced."""
import networkx as nx
import numpy as np
from build_network import build_network
from load_data import load_alliances, load_disputes


def get_sign_matrix(graph):
    """Return a table of signs: +1 for an alliance, -1 for a dispute and 0 for no link."""
    return nx.to_numpy_array(graph, weight="sign")


def count_triangles(signs):
    """Return the number of +++, ++-, +-- and --- triangles, in that order."""
    # Two tables of 0s and 1s: one for the alliances and one for the disputes.
    plus = (signs == 1).astype(float)
    minus = (signs == -1).astype(float)

    # For every pair of states, count the other states they share.
    shared_allies = plus @ plus
    shared_opponents = minus @ minus

    # Keep the pairs that are linked themselves, because those close a triangle.
    # Then divide by the number of times each triangle was counted.
    ppp = (shared_allies * plus).sum() / 6
    ppm = (shared_allies * minus).sum() / 2
    pmm = (shared_opponents * plus).sum() / 2
    mmm = (shared_opponents * minus).sum() / 6
    return np.array([ppp, ppm, pmm, mmm]).astype(int)


def balanced_share(counts):
    """Return the share of triangles that are balanced, meaning +++ or +--."""
    ppp, ppm, pmm, mmm = counts
    return (ppp + pmm) / (ppp + ppm + pmm + mmm)


def print_table(counts_1980, counts_all):
    """Print the counts and the balanced share as a table."""
    # One row for each triangle type, in the same order as count_triangles.
    types = [
        ("+++", "three allies", "yes"),
        ("++-", "two states in dispute that share an ally", "no"),
        ("+--", "two allies with a shared opponent", "yes"),
        ("---", "three states all in dispute", "no"),
    ]
    # <42 means 42 characters wide, starting on the left. >10 lines up on the right.
    print(f"{'Type':<10}{'Meaning':<42}{'Balanced':<10}{'1980':>10}{'1946-2012':>12}")
    print("-" * 84)
    for i in range(4):
        name, meaning, balanced = types[i]
        print(f"{name:<10}{meaning:<42}{balanced:<10}{counts_1980[i]:>10,}{counts_all[i]:>12,}")
    print("-" * 84)
    print(f"{'Total triangles':<62}{counts_1980.sum():>10,}{counts_all.sum():>12,}")
    print(f"{'Balanced share':<62}{balanced_share(counts_1980):>10.1%}{balanced_share(counts_all):>12.1%}")


if __name__ == "__main__":
    alliances = load_alliances()
    disputes = load_disputes()

    graph = build_network(alliances, disputes, 1980)
    counts_1980 = count_triangles(get_sign_matrix(graph))

    # Count each year separately, then add the counts together.
    counts_all = np.zeros(4, dtype=int)
    for year in range(1946, 2013):
        graph = build_network(alliances, disputes, year)
        counts_all += count_triangles(get_sign_matrix(graph))

    print_table(counts_1980, counts_all)
