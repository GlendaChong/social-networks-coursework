"""Check whether one large alliance bloc explains the balance."""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from balance import balanced_share, count_triangles, get_sign_matrix
from build_network import build_network
from load_data import load_alliances, load_disputes
from null_models import PROCESSES, SEED, SHUFFLE_RUNS, YEARS, run_swaps, shuffle_signs, summarise

RESULTS_FILE = Path(__file__).parent.parent / "results" / "remove_blocs.csv"

# The treaty numbers (version4id) of each bloc in the alliances file.
BLOCS = {
    "Rio Pact": [198, 210],
    "Arab League": [199, 230],
    "NATO and WEU": [218, 227],
    "ECOWAS": [300, 318],
    "Post-Soviet pacts": [349, 350],
    "Warsaw Pact": [243],
}
BLOCS["All six"] = sum(BLOCS.values(), [])  # joins the six lists into one


def run_year(year, signs):
    """Return the real and random triangle counts for one year."""
    rng = np.random.default_rng([SEED, year])
    one_region = [0] * len(signs)  # regions are not used here
    shuffled = [count_triangles(shuffle_signs(signs, rng)) for run in range(SHUFFLE_RUNS)]
    return {
        "Real": count_triangles(signs),
        "Signs shuffled": np.array(shuffled),
        "Degrees kept": run_swaps(signs, one_region, rng),
    }


def test_bloc(bloc, alliances, disputes, pool):
    """Remove one bloc's treaties, rebuild every year and compare with random networks."""
    remaining = alliances[~alliances["version4id"].isin(BLOCS[bloc])]
    tasks = []
    for year in YEARS:
        graph = build_network(remaining, disputes, year)
        tasks.append((year, get_sign_matrix(graph)))
    yearly = pool.starmap(run_year, tasks, chunksize=1)

    real = balanced_share(sum(result["Real"] for result in yearly))
    rows = []
    for model in ("Signs shuffled", "Degrees kept"):
        totals = sum(result[model] for result in yearly)
        shares = np.array([balanced_share(counts) for counts in totals])
        rows.append({"removed": bloc, **summarise(model, real, shares)})
    return rows


def print_table(summary):
    """Print the summary as a table."""
    print(f"{'Bloc removed':<19}{'Random network':<16}{'Real':>8}{'Mean':>8}{'Middle 95%':>18}{'p-value':>9}")
    print("-" * 78)
    for i, row in summary.iterrows():
        middle = f"{row['random_low']:.1%} to {row['random_high']:.1%}"
        print(f"{row['removed']:<19}{row['model']:<16}{row['real_share']:>8.1%}"
              f"{row['random_mean']:>8.1%}{middle:>18}{row['p_value']:>9.3f}")


if __name__ == "__main__":
    alliances = load_alliances()
    disputes = load_disputes()

    print("Running...")
    rows = []
    with Pool(PROCESSES) as pool:
        for bloc in BLOCS:
            rows += test_bloc(bloc, alliances, disputes, pool)

    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS_FILE, index=False)
    print()
    print_table(summary)
