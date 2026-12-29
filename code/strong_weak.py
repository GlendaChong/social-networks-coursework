"""Compare conflict among the allies of strong and weak alliances."""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from balance import count_triangles, get_sign_matrix
from build_network import build_network
from load_data import load_alliances, load_disputes
from null_models import PROCESSES, SEED, YEARS, run_swaps, summarise

RESULTS_FILE = Path(__file__).parent.parent / "results" / "strong_weak.csv"
PERIODS = {
    "1946-2012": range(1946, 2013),
    "1946-1991": range(1946, 1992),
    "1992-2012": range(1992, 2013),
}


def split_alliances(alliances):
    """Return two tables: the strong alliances and the weak ones."""
    # A pair is strong in a year if any of its alliances that year promises defence.
    pair_and_year = alliances.groupby(["ccode1", "ccode2", "year"])
    strong = pair_and_year["defense"].transform("max") == 1
    return alliances[strong], alliances[~strong]


def count_ally_pairs(signs):
    """For every state, count the pairs of its allies, then add them up."""
    allies = (signs == 1).sum(axis=1)
    return (allies * (allies - 1) // 2).sum()


def run_year(year, strong_signs, weak_signs):
    """Return the conflicts and pairs of allies in one year, for each strength."""
    rng = np.random.default_rng([SEED, year])
    results = {}
    for strength, signs in (("strong", strong_signs), ("weak", weak_signs)):
        one_region = [0] * len(signs)  # regions are not used here
        # Position 1 is the ++- triangles: two allies of a state in dispute.
        results[strength] = {
            "conflicts": count_triangles(signs)[1],
            "random_conflicts": run_swaps(signs, one_region, rng)[:, 1],
            "pairs": count_ally_pairs(signs),  # swaps never change this number
        }
    return results


def add_years(yearly, years, strength):
    """Add the years together. Return the conflicts, the pairs of allies and the random rates."""
    conflicts = sum(yearly[year][strength]["conflicts"] for year in years)
    pairs = sum(yearly[year][strength]["pairs"] for year in years)
    random_conflicts = sum(yearly[year][strength]["random_conflicts"] for year in years)
    return conflicts, pairs, random_conflicts / pairs


def print_table(summary):
    """Print the summary as a table. The gap is the weak rate minus the strong rate."""
    print(f"{'Period':<12}{'Strong':>8}{'Weak':>8}{'Gap':>8}{'Random gap':>12}{'Middle 95%':>18}{'p-value':>9}")
    print("-" * 75)
    for i, row in summary.iterrows():
        middle = f"{row['random_low']:.2%} to {row['random_high']:.2%}"
        print(f"{row['period']:<12}{row['strong_rate']:>8.2%}{row['weak_rate']:>8.2%}{row['real_gap']:>8.2%}"
              f"{row['random_mean']:>12.2%}{middle:>18}{row['p_value']:>9.3f}")


if __name__ == "__main__":
    strong_alliances, weak_alliances = split_alliances(load_alliances())
    disputes = load_disputes()

    tasks = []
    for year in YEARS:
        strong_graph = build_network(strong_alliances, disputes, year)
        weak_graph = build_network(weak_alliances, disputes, year)
        tasks.append((year, get_sign_matrix(strong_graph), get_sign_matrix(weak_graph)))

    print("Running...")
    with Pool(PROCESSES) as pool:
        results = pool.starmap(run_year, tasks, chunksize=1)
    yearly = dict(zip(YEARS, results))

    print()
    rows = []
    for period, years in PERIODS.items():
        conflicts, pairs, random_strong = add_years(yearly, years, "strong")
        strong = conflicts / pairs
        print(f"{period}, strong: {conflicts:,} of {pairs:,} pairs of allies were in dispute")

        conflicts, pairs, random_weak = add_years(yearly, years, "weak")
        weak = conflicts / pairs
        print(f"{period}, weak: {conflicts:,} of {pairs:,} pairs of allies were in dispute")

        result = summarise(period, weak - strong, random_weak - random_strong)
        rows.append({"strong_rate": round(strong, 4), "weak_rate": round(weak, 4), **result})

    summary = pd.DataFrame(rows).rename(columns={"model": "period", "real_share": "real_gap"})
    summary.to_csv(RESULTS_FILE, index=False)
    print()
    print_table(summary)
