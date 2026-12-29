"""Check that the results don't depend on the choices made (Sections 3.7, 4.2 and 4.4)."""
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from balance import count_triangles, get_sign_matrix
from build_network import build_network, get_allied_pairs
from later_disputes import get_dispute_rates, standardise
from load_data import DATA_FOLDER, load_alliances, load_disputes
from null_models import (PROCESSES, SEED, SHUFFLE_RUNS, SWAP_RUNS, YEARS, check_degrees,
                         get_region, shuffle_signs, summarise, swap_links)
from triangle_details import get_measures

RESULTS_FOLDER = Path(__file__).parent.parent / "results"


# ---------- Check 1: is the counting right? (Section 3.7) ----------

def check_1907():
    """Count the triangles between the European powers in 1907, where the answer is known."""
    side_1 = ["Britain", "France", "Russia"]
    side_2 = ["Germany", "Austria-Hungary", "Italy"]
    graph = nx.Graph()
    for a, b in combinations(side_1 + side_2, 2):
        same_side = (a in side_1) == (b in side_1)
        graph.add_edge(a, b, sign=1 if same_side else -1)
    counts = count_triangles(get_sign_matrix(graph))
    # Two camps: 2 triangles inside a camp (+++) and 18 across the camps (+--).
    if list(counts) != [2, 0, 18, 0]:
        raise ValueError("The 1907 example is wrong")
    print("1907 example: 20 triangles, all balanced. Correct.")


def check_random_graphs():
    """Count triangles one by one in 20 random graphs and compare with count_triangles."""
    rng = np.random.default_rng(SEED)
    for graph in range(20):
        signs = np.triu(rng.choice([-1, 0, 1], size=(14, 14)), 1)
        signs = signs + signs.T
        slow_counts = [0, 0, 0, 0]
        for a, b, c in combinations(range(14), 3):
            sides = [signs[a, b], signs[a, c], signs[b, c]]
            if 0 not in sides:
                slow_counts[sides.count(-1)] += 1  # the number of disputes gives the type
        if list(count_triangles(signs)) != slow_counts:
            raise ValueError("The two ways of counting disagree")
    print("20 random graphs: both ways of counting agree. Correct.")


# ---------- Check 2: other settings for the random networks (Section 4.2) ----------

def get_small_region(code):
    """Return one of nine smaller regions, using the first digit of the state code."""
    return min(code // 100, 8)


def build_dyadic_network(alliances, dyadic, year):
    """Build the network with disputes from the file that lists who faced whom."""
    rows = dyadic[(dyadic["year"] == year) & (dyadic[["hihosta", "hihostb"]].max(axis=1) >= 3)]
    graph = nx.Graph()
    for a, b in get_allied_pairs(alliances, year):
        graph.add_edge(a, b, sign=1)
    for a, b in zip(rows["statea"], rows["stateb"]):
        graph.add_edge(a, b, sign=-1)
    return graph


def run_swaps(signs, regions, rounds, rng):
    """Swap links as in null_models.py, but with several rounds of 10 swaps per link."""
    counts = []
    alliances_kept = []
    disputes_kept = []
    network = signs
    for run in range(SWAP_RUNS):
        for i in range(rounds):
            network = swap_links(network, regions, rng)
        check_degrees(signs, network, regions)
        counts.append(count_triangles(network))
        # Links that are the same as in the real network. Each one appears twice.
        alliances_kept.append(((signs == 1) & (network == 1)).sum() / 2)
        disputes_kept.append(((signs == -1) & (network == -1)).sum() / 2)
    return {
        "real": count_triangles(signs),
        "random": np.array(counts),
        "links": np.array([(signs == 1).sum() / 2, (signs == -1).sum() / 2]),
        "kept": np.array([np.mean(alliances_kept), np.mean(disputes_kept)]),
    }


def run_year(year, signs, codes, dyadic_signs):
    """Return the counts of every check for one year."""
    rng = np.random.default_rng([SEED, year, 1])  # different draws from the main analysis
    one_region = [0] * len(codes)
    regions = [get_region(code) for code in codes]
    small_regions = [get_small_region(code) for code in codes]
    shuffled = [count_triangles(shuffle_signs(dyadic_signs, rng)) for run in range(SHUFFLE_RUNS)]
    return {
        "Degrees kept, 50 swaps per link": run_swaps(signs, one_region, 5, rng),
        "Regions kept, 100 swaps per link": run_swaps(signs, regions, 10, rng),
        "Nine smaller regions kept": run_swaps(signs, small_regions, 1, rng),
        "Dyadic file, signs shuffled": {"real": count_triangles(dyadic_signs), "random": np.array(shuffled)},
        "Dyadic file, degrees kept": run_swaps(dyadic_signs, [0] * len(dyadic_signs), 1, rng),
    }


def check_networks():
    """Compare the real balance with chance under each other setting."""
    alliances = load_alliances()
    disputes = load_disputes()
    dyadic = pd.read_csv(DATA_FOLDER / "dyadic_mid_4.03.csv")
    tasks = []
    for year in YEARS:
        graph = build_network(alliances, disputes, year)
        dyadic_graph = build_dyadic_network(alliances, dyadic, year)
        tasks.append((year, get_sign_matrix(graph), list(graph.nodes), get_sign_matrix(dyadic_graph)))
    with Pool(PROCESSES) as pool:
        yearly = pool.starmap(run_year, tasks, chunksize=1)

    rows = []
    for check in yearly[0]:
        real = get_measures(sum(result[check]["real"] for result in yearly))
        random = get_measures(sum(result[check]["random"] for result in yearly))
        kept = [None, None]
        if "kept" in yearly[0][check]:
            kept = sum(result[check]["kept"] for result in yearly) / sum(result[check]["links"] for result in yearly)
            kept = kept.round(3)
        for measure in ("Balanced", "Conflict balanced"):
            result = summarise(check, real[measure], random[measure])
            rows.append({"measure": measure, **result, "alliances_kept": kept[0], "disputes_kept": kept[1]})
    return pd.DataFrame(rows).rename(columns={"model": "check"})


# ---------- Check 3: other settings for the later disputes test (Section 4.4) ----------

def check_later_disputes():
    """Repeat the levels test of later_disputes.py with other settings."""
    table = pd.read_csv(RESULTS_FOLDER / "later_disputes_yearly.csv", index_col="year")
    rates = get_dispute_rates(load_disputes())
    # Each check: its name, the years ahead to look, the lags and whether to control for the rate.
    checks = [("Main test", [1], 4, True)]
    for lags in (0, 1, 2, 8, 12):
        checks.append((f"Errors with {lags} lags", [1], lags, True))
    checks += [
        ("Disputes two years later", [2], 4, True),
        ("Disputes three years later", [3], 4, True),
        ("Average of the next two years", [1, 2], 4, True),
        ("No control for this year's rate", [1], 4, False),
    ]
    rows = []
    for name, years_ahead, lags, use_control in checks:
        data = table[["score", "rate"]].copy()
        data["outcome"] = sum(rates.reindex(data.index + k).to_numpy() for k in years_ahead) / len(years_ahead)
        data = data.dropna()
        data["score"] = standardise(data["score"])
        data["trend"] = data.index - 1946
        data["after_1991"] = (data.index > 1991).astype(int)
        formula = "outcome ~ score + trend + after_1991" + (" + rate" if use_control else "")
        model = smf.ols(formula, data).fit(
            cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}, use_t=True
        )
        rows.append({
            "check": name,
            "years": int(model.nobs),
            "coefficient": round(model.params["score"], 3),
            "standard_error": round(model.bse["score"], 3),
            "p_value": round(model.pvalues["score"], 3),
        })
    return pd.DataFrame(rows)


def print_networks(table):
    """Print the checks on the random networks."""
    print(f"{'Check':<34}{'Real':>8}{'Mean':>8}{'Middle 95%':>19}{'p-value':>9}{'Links kept (+ / -)':>20}")
    print("-" * 98)
    for i, row in table[table["measure"] == "Balanced"].iterrows():
        middle = f"{row['random_low']:.2%} to {row['random_high']:.2%}"
        kept = "all" if pd.isna(row["alliances_kept"]) else f"{row['alliances_kept']:.0%} / {row['disputes_kept']:.0%}"
        print(f"{row['check']:<34}{row['real_share']:>8.2%}{row['random_mean']:>8.2%}{middle:>19}"
              f"{row['p_value']:>9.3f}{kept:>20}")


def print_later_disputes(table):
    """Print the checks on the later disputes test."""
    print(f"{'Check':<34}{'Years':>6}{'Coefficient':>13}{'Standard error':>16}{'p-value':>9}")
    print("-" * 78)
    for i, row in table.iterrows():
        print(f"{row['check']:<34}{row['years']:>6}{row['coefficient']:>13.3f}"
              f"{row['standard_error']:>16.3f}{row['p_value']:>9.3f}")


if __name__ == "__main__":
    check_1907()
    check_random_graphs()

    later = check_later_disputes()
    later.to_csv(RESULTS_FOLDER / "robustness_later_disputes.csv", index=False)
    print()
    print_later_disputes(later)

    print()
    print("Running...")
    networks = check_networks()
    networks.to_csv(RESULTS_FOLDER / "robustness_networks.csv", index=False)
    print()
    print_networks(networks)
