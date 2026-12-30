"""Check the rule that a dispute replaces an alliance when a pair of states has both."""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from balance import count_triangles, get_sign_matrix
from build_network import build_network, get_allied_pairs, get_dispute_pairs
from load_data import load_alliances, load_disputes
from null_models import PROCESSES, YEARS, run_year, summarise
from triangle_details import get_measures

RESULTS_FILE = Path(__file__).parent.parent / "results" / "dispute_rule.csv"
RULES = ["Dispute replaces alliance", "Alliance replaces dispute", "Pairs with both left out"]
MEASURES = ["Balanced", "Number of ++-"]


def apply_rule(graph, both, rule):
    """Return a copy of the network that treats the pairs with both links by another rule."""
    graph = graph.copy()  # build_network already uses the first rule
    for a, b in both:
        if rule == "Alliance replaces dispute":
            graph[a][b]["sign"] = 1
        if rule == "Pairs with both left out":
            graph.remove_edge(a, b)
    return graph


def count_shared_allies(graph, both):
    """Return the number of ++- triangles whose dispute is between two allied states."""
    total = 0
    for a, b in both:
        allies_a = {state for state in graph[a] if graph[a][state]["sign"] == 1}
        allies_b = {state for state in graph[b] if graph[b][state]["sign"] == 1}
        total += len(allies_a & allies_b)
    return total


def compare_rule(rule, tasks, pool):
    """Compare the network under one rule with the three kinds of random network."""
    yearly = pool.starmap(run_year, tasks, chunksize=1)
    real = get_measures(sum(count_triangles(signs) for year, signs, codes in tasks))
    rows = []
    for model in yearly[0]:
        # Add run 1 of every year together, then run 2, and so on.
        random = get_measures(sum(result[model] for result in yearly))
        for measure in MEASURES:
            rows.append({"rule": rule, "measure": measure, **summarise(model, real[measure], random[measure])})
    return rows


def print_table(table):
    """Print the comparisons, with shares as percentages and counts as whole numbers."""
    print(f"{'Rule':<27}{'Measure':<15}{'Random network':<16}{'Real':>8}{'Mean':>8}{'Middle 95%':>18}{'p-value':>9}")
    print("-" * 101)
    for i, row in table.iterrows():
        style = ".1%" if row["measure"] == "Balanced" else ",.0f"
        middle = f"{row['random_low']:{style}} to {row['random_high']:{style}}"
        print(f"{row['rule']:<27}{row['measure']:<15}{row['model']:<16}{row['real_share']:>8{style}}"
              f"{row['random_mean']:>8{style}}{middle:>18}{row['p_value']:>9.3f}")


if __name__ == "__main__":
    alliances = load_alliances()
    disputes = load_disputes()

    tasks = {rule: [] for rule in RULES}
    dispute_links = 0
    allied_links = 0
    allied_triangles = 0
    for year in YEARS:
        graph = build_network(alliances, disputes, year)
        dispute_pairs = get_dispute_pairs(disputes, year)
        both = get_allied_pairs(alliances, year) & dispute_pairs
        dispute_links += len(dispute_pairs)
        allied_links += len(both)
        allied_triangles += count_shared_allies(graph, both)
        for rule in RULES:
            network = apply_rule(graph, both, rule)
            tasks[rule].append((year, get_sign_matrix(network), list(network.nodes)))

    print("Running...")
    rows = []
    with Pool(PROCESSES) as pool:
        for rule in RULES:
            rows += compare_rule(rule, tasks[rule], pool)
    table = pd.DataFrame(rows)

    # Add the counts at the end. They have no random networks, so those columns stay empty.
    counts = pd.DataFrame([
        {"rule": RULES[0], "measure": "Dispute links", "real_share": dispute_links},
        {"rule": RULES[0], "measure": "Dispute links between allies", "real_share": allied_links},
        {"rule": RULES[0], "measure": "Number of ++- from those links", "real_share": allied_triangles},
    ])
    table_and_counts = pd.concat([table, counts]).rename(columns={"real_share": "real"})
    table_and_counts.to_csv(RESULTS_FILE, index=False)

    print()
    print_table(table)
    print()
    print(f"Dispute links between allies: {allied_links:,} of {dispute_links:,}")
    print(f"++- triangles from those links: {allied_triangles:,}")
