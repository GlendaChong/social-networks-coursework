"""Compare the share of balanced triangles with three kinds of random network."""
import os

# Each year runs in its own process, so numpy only needs one thread in each.
os.environ["OMP_NUM_THREADS"] = "1"

from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from balance import balanced_share, count_triangles, get_sign_matrix
from build_network import build_network
from load_data import load_alliances, load_disputes

YEARS = range(1946, 2013)
SHUFFLE_RUNS = 1000
SWAP_RUNS = 200
SWAPS_PER_LINK = 10
SEED = 123
PROCESSES = 4
RESULTS_FILE = Path(__file__).parent.parent / "results" / "null_models.csv"
YEARLY_FILE = Path(__file__).parent.parent / "results" / "null_models_yearly.csv"


def get_region(code):
    """Return the region number of a state, using its Correlates of War code."""
    if code < 200:
        return 0  # Americas
    if code < 400:
        return 1  # Europe
    if code < 600:
        return 2  # Sub-Saharan Africa
    if code < 700:
        return 3  # Middle East and North Africa
    return 4  # Asia and Oceania


def shuffle_signs(signs, rng):
    """Model 1: keep every link, but shuffle the +1 and -1 signs over them."""
    rows, columns = np.nonzero(np.triu(signs))  # triu lists each link once
    new_signs = np.zeros_like(signs)
    new_signs[rows, columns] = rng.permutation(signs[rows, columns])
    return new_signs + new_signs.T


def swap_links(signs, regions, rng, success_shares=None):
    """Models 2 and 3: swap the ends of links that have the same sign and regions.

    If a list is given as success_shares, the share of tries that succeeded is added to it.
    """
    signs = signs.astype(int).tolist()  # single cells are faster to read in a list
    links = []
    groups = {}  # links in the same group are allowed to swap ends
    group_of = []
    for a in range(len(signs)):
        for b in range(a + 1, len(signs)):
            if signs[a][b] != 0:
                # Put the lower region first, so that the ends match by region.
                first, second = (a, b) if regions[a] <= regions[b] else (b, a)
                group = (signs[a][b], regions[first], regions[second])
                groups.setdefault(group, []).append(len(links))
                group_of.append(group)
                links.append((first, second))

    # Draw all the random numbers at once, because that is faster.
    tries = SWAPS_PER_LINK * len(links)
    first_links = rng.integers(len(links), size=tries).tolist()
    second_links = rng.random(tries).tolist()
    flips = (rng.random(tries) < 0.5).tolist()
    swaps_made = 0

    for i, position, flip in zip(first_links, second_links, flips):
        group = group_of[i]
        partners = groups[group]
        j = partners[int(position * len(partners))]
        a, b = links[i]
        c, d = links[j]
        # Inside one region either end can come first, so flip half the time.
        if flip and group[1] == group[2]:
            c, d = d, c
        # Swap a-b and c-d into a-d and c-b, unless that makes a self-link
        # or puts a second link on a pair.
        if a == d or c == b or signs[a][d] != 0 or signs[c][b] != 0:
            continue
        sign = group[0]
        signs[a][b] = signs[b][a] = signs[c][d] = signs[d][c] = 0
        signs[a][d] = signs[d][a] = signs[c][b] = signs[b][c] = sign
        links[i] = (a, d)
        links[j] = (c, b)
        swaps_made += 1
    if success_shares is not None:
        success_shares.append(swaps_made / tries)
    return np.array(signs)


def check_degrees(old, new, regions):
    """Stop if any state's number of allies or opponents in any region has changed."""
    for sign in (1, -1):
        for region in set(regions):
            in_region = np.array(regions) == region
            old_degrees = (old == sign)[:, in_region].sum(axis=1)
            new_degrees = (new == sign)[:, in_region].sum(axis=1)
            if not np.array_equal(old_degrees, new_degrees):
                raise ValueError("The swaps changed a state's degree")


def run_swaps(signs, regions, rng):
    """Make the swapped networks one after another and count their triangles."""
    counts = []
    network = signs
    for run in range(SWAP_RUNS):
        network = swap_links(network, regions, rng)
        check_degrees(signs, network, regions)
        counts.append(count_triangles(network))
    return np.array(counts)


def run_year(year, signs, codes):
    """Return the triangle counts of every random network for one year."""
    rng = np.random.default_rng([SEED, year])
    regions = [get_region(code) for code in codes]
    one_region = [0] * len(codes)  # model 2 ignores regions
    shuffled = [count_triangles(shuffle_signs(signs, rng)) for run in range(SHUFFLE_RUNS)]
    return {
        "Signs shuffled": np.array(shuffled),
        "Degrees kept": run_swaps(signs, one_region, rng),
        "Regions kept": run_swaps(signs, regions, rng),
    }


def summarise(model, real, shares):
    """Compare the real share with the shares from one kind of random network."""
    mean = shares.mean()
    low, high = np.percentile(shares, [2.5, 97.5])
    as_far = (abs(shares - mean) >= abs(real - mean)).sum()
    return {
        "model": model,
        "runs": len(shares),
        "real_share": round(real, 4),
        "random_mean": round(mean, 4),
        "random_low": round(low, 4),
        "random_high": round(high, 4),
        "p_value": round((as_far + 1) / (len(shares) + 1), 4),
    }


def print_table(summary):
    """Print the summary as a table."""
    print(f"Real balanced share, 1946-2012: {summary['real_share'][0]:.2%}")
    print()
    print(f"{'Random network':<18}{'Runs':>8}{'Mean':>10}{'Middle 95%':>20}{'p-value':>10}")
    print("-" * 66)
    for i, row in summary.iterrows():
        middle = f"{row['random_low']:.2%} to {row['random_high']:.2%}"
        print(f"{row['model']:<18}{row['runs']:>8,}{row['random_mean']:>10.2%}{middle:>20}{row['p_value']:>10.3f}")


if __name__ == "__main__":
    alliances = load_alliances()
    disputes = load_disputes()

    tasks = []
    real_total = np.zeros(4, dtype=int)
    for year in YEARS:
        graph = build_network(alliances, disputes, year)
        signs = get_sign_matrix(graph)
        real_total += count_triangles(signs)
        tasks.append((year, signs, list(graph.nodes)))

    print("Running...")
    with Pool(PROCESSES) as pool:
        yearly = pool.starmap(run_year, tasks, chunksize=1)

    rows = []
    for model in yearly[0]:
        # Add run 1 of every year together, then run 2, and so on.
        totals = sum(result[model] for result in yearly)
        shares = np.array([balanced_share(counts) for counts in totals])
        rows.append(summarise(model, balanced_share(real_total), shares))

    summary = pd.DataFrame(rows)
    RESULTS_FILE.parent.mkdir(exist_ok=True)
    summary.to_csv(RESULTS_FILE, index=False)

    # Also save the comparison for each year on its own, for the figures.
    yearly_rows = []
    for (year, signs, codes), result in zip(tasks, yearly):
        real = balanced_share(count_triangles(signs))
        for model in result:
            shares = np.array([balanced_share(counts) for counts in result[model]])
            yearly_rows.append({"year": year, **summarise(model, real, shares)})
    pd.DataFrame(yearly_rows).to_csv(YEARLY_FILE, index=False)

    print()
    print_table(summary)
