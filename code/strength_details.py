"""Compare strong and weak alliances in more detail (Tables 5, A1, A2, C1 and C2)."""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from balance import count_triangles, get_sign_matrix
from build_network import build_network
from load_data import load_alliances, load_disputes
from null_models import (PROCESSES, SEED, SHUFFLE_RUNS, SWAP_RUNS, YEARS, check_degrees,
                         get_region, shuffle_signs, summarise, swap_links)
from remove_blocs import BLOCS
from strong_weak import PERIODS, count_ally_pairs, split_alliances
from triangle_details import MODELS, get_measures

RESULTS_FOLDER = Path(__file__).parent.parent / "results"


def count_network(signs, same_region):
    """Return seven counts for one network.

    0 to 3: the +++, ++-, +-- and --- triangles
    4: pairs of allies, counted once for every state they are both allied with
    5: pairs of allies from the same region
    6: pairs of allies from the same region that are in dispute with each other
    """
    plus = (signs == 1).astype(float)
    shared_allies = plus @ plus
    pairs_same = (shared_allies * same_region).sum() / 2
    conflicts_same = (shared_allies * same_region * (signs == -1)).sum() / 2
    return np.array([*count_triangles(signs), count_ally_pairs(signs), pairs_same, conflicts_same])


def make_random_networks(model, signs, regions, rng):
    """Make the random networks of one model, one at a time."""
    if model == "Signs shuffled":
        for run in range(SHUFFLE_RUNS):
            yield shuffle_signs(signs, rng)
    else:
        if model == "Degrees kept":
            regions = [0] * len(signs)  # treat the whole world as one region
        network = signs
        for run in range(SWAP_RUNS):
            network = swap_links(network, regions, rng)
            check_degrees(signs, network, regions)
            yield network


def run_year(year, networks, models):
    """Return the real and random counts of the strong and weak networks for one year."""
    # Degrees kept comes first in the list of models, as in strong_weak.py, so that both
    # scripts make the same random networks.
    rng = np.random.default_rng([SEED, year])
    results = {}
    for model in models:
        for strength, (signs, codes) in networks.items():
            regions = np.array([get_region(code) for code in codes])
            same_region = regions[:, None] == regions
            np.fill_diagonal(same_region, False)  # a state is not a pair with itself
            results["Real", strength] = count_network(signs, same_region)
            results[model, strength] = np.array([
                count_network(network, same_region)
                for network in make_random_networks(model, signs, regions.tolist(), rng)
            ])
    return results


def run_all_years(alliances, disputes, models, pool):
    """Build the strong and weak networks of every year and count them."""
    strong_alliances, weak_alliances = split_alliances(alliances)
    tasks = []
    for year in YEARS:
        networks = {}
        for strength, table in (("strong", strong_alliances), ("weak", weak_alliances)):
            graph = build_network(table, disputes, year)
            networks[strength] = (get_sign_matrix(graph), list(graph.nodes))
        tasks.append((year, networks, models))
    return dict(zip(YEARS, pool.starmap(run_year, tasks, chunksize=1)))


def get_rates(counts):
    """Return the share of pairs of allies in dispute: all, same region, different regions."""
    counts = np.transpose(counts)
    conflicts, pairs, pairs_same, conflicts_same = counts[1], counts[4], counts[5], counts[6]
    return {
        "all": conflicts / pairs,
        "same region": conflicts_same / pairs_same,
        "different regions": (conflicts - conflicts_same) / (pairs - pairs_same),
    }


def compare(group, yearly, years, models):
    """Add the years together. Return the rows for the balance and conflict rate tables."""
    total = {key: sum(yearly[year][key] for year in years) for key in yearly[years[0]]}
    balance_rows = []
    rate_rows = []
    for model in models:
        for strength in ("strong", "weak"):
            real = get_measures(total["Real", strength][:4])
            random = get_measures(total[model, strength][:, :4])
            for measure in ("Balanced", "Conflict balanced", "Weakly balanced"):
                result = summarise(model, real[measure], random[measure])
                balance_rows.append({"group": group, "strength": strength, "measure": measure, **result})

        real_strong = get_rates(total["Real", "strong"])
        real_weak = get_rates(total["Real", "weak"])
        random_strong = get_rates(total[model, "strong"])
        random_weak = get_rates(total[model, "weak"])
        for pairs in real_strong:
            for name, real, random in (
                ("strong", real_strong[pairs], random_strong[pairs]),
                ("weak", real_weak[pairs], random_weak[pairs]),
                ("gap", real_weak[pairs] - real_strong[pairs], random_weak[pairs] - random_strong[pairs]),
            ):
                result = summarise(model, real, random)
                rate_rows.append({"group": group, "pairs": pairs, "strength": name, **result})
    return balance_rows, rate_rows


def print_table(title, table, labels, digits):
    """Print the real value next to the average of each random model."""
    print()
    print(title)
    print(" " * 45 + f"{'Real':>8}" + "".join(f"{model:>18}" for model in MODELS))
    print("-" * 107)
    for names, rows in table.groupby(labels, sort=False):
        line = f"{names[0]:<27}{names[1]:<18}{rows['real_share'].iloc[0]:>8.{digits}%}"
        rows = rows.set_index("model")
        for model in MODELS:
            if model in rows.index:  # the bloc tests don't use the regions model
                mean, p = rows.loc[model, ["random_mean", "p_value"]]
                line += f"{f'{mean:.{digits}%} ({p:.3f})':>18}"
        print(line)


if __name__ == "__main__":
    alliances = load_alliances()
    disputes = load_disputes()
    balance_rows = []
    rate_rows = []

    print("Running...")
    with Pool(PROCESSES) as pool:
        models = ["Degrees kept", "Regions kept", "Signs shuffled"]
        yearly = run_all_years(alliances, disputes, models, pool)
        for period, years in PERIODS.items():
            balance, rates = compare(period, yearly, years, models)
            balance_rows += balance
            rate_rows += rates

        models = ["Degrees kept", "Signs shuffled"]
        for bloc, treaties in BLOCS.items():
            remaining = alliances[~alliances["version4id"].isin(treaties)]
            without_bloc = run_all_years(remaining, disputes, models, pool)
            balance, rates = compare("Without " + bloc, without_bloc, YEARS, models)
            balance_rows += balance
            rate_rows += rates

    balance = pd.DataFrame(balance_rows)
    rates = pd.DataFrame(rate_rows).rename(columns={"real_share": "real_rate"})
    balance.to_csv(RESULTS_FOLDER / "strength_balance.csv", index=False)
    rates.to_csv(RESULTS_FOLDER / "strength_conflict_rates.csv", index=False)

    rates = rates.rename(columns={"real_rate": "real_share"})
    print("The random columns are averages, with p-values in brackets.")
    for measure in ("Balanced", "Conflict balanced"):
        print_table(f"{measure} triangles", balance[balance["measure"] == measure], ["group", "strength"], 1)
    print_table("Conflict rate of pairs of allies", rates[rates["pairs"] == "all"], ["group", "strength"], 2)
    by_region = rates[rates["group"].isin(PERIODS) & (rates["pairs"] != "all")].copy()
    by_region["name"] = by_region["group"] + ", " + by_region["pairs"].str.replace(" regions", "").str.replace(" region", "")
    print_table("Conflict rate by region", by_region, ["name", "strength"], 2)
