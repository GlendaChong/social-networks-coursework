"""Compare each type of triangle with chance, by period and without blocs (Tables 2, 3 and 4)."""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import null_models
import remove_blocs
from balance import count_triangles, get_sign_matrix
from build_network import build_network
from load_data import load_alliances, load_disputes

RESULTS_FILE = Path(__file__).parent.parent / "results" / "triangle_details.csv"
YEARS = null_models.YEARS
PERIODS = {
    "1946-2012": range(1946, 2013),
    "1946-1991": range(1946, 1992),
    "1992-2012": range(1992, 2013),
}
MODELS = ["Signs shuffled", "Degrees kept", "Regions kept"]


def get_measures(counts):
    """Turn triangle counts into measures. Works for one network or for many at once."""
    ppp, ppm, pmm, mmm = np.transpose(counts)
    total = ppp + ppm + pmm + mmm
    return {
        "Balanced": (ppp + pmm) / total,
        "+++": ppp / total,
        "++-": ppm / total,
        "+--": pmm / total,
        "---": mmm / total,
        "Conflict balanced": pmm / (pmm + ppm),  # only triangles with one or two disputes
        "Weakly balanced": 1 - ppm / total,  # also accepts ---
        "Number of triangles": total,
        "Number of ++-": ppm,
        "Number of +++": ppp,
    }


def compare(group, yearly, years):
    """Add the years together and compare every measure with the random networks."""
    real = get_measures(sum(yearly[year]["Real"] for year in years))
    rows = []
    for model in MODELS:
        if model not in yearly[years[0]]:
            continue  # the bloc tests don't use the regions model
        random = get_measures(sum(yearly[year][model] for year in years))
        for measure in real:
            result = null_models.summarise(model, real[measure], random[measure])
            rows.append({"group": group, "measure": measure, **result})
    return rows


def print_all_years(table):
    """Print every measure for all years (Tables 2 and 3)."""
    rows = table[table["group"] == "1946-2012"]
    print("All years, 1946-2012 (the random columns are averages)")
    print(f"{'Measure':<22}{'Real':>10}" + "".join(f"{model:>16}" for model in MODELS))
    print("-" * 80)
    for measure in rows["measure"].unique():
        values = rows[rows["measure"] == measure]
        style = ",.0f" if measure.startswith("Number") else ".2%"
        print(f"{measure:<22}{values['real_share'].iloc[0]:>10{style}}"
              + "".join(f"{mean:>16{style}}" for mean in values["random_mean"]))


def print_groups(table, measure):
    """Print one measure for each period and with each bloc removed (Table 4)."""
    rows = table[table["measure"] == measure]
    print(f"{measure} triangles (p-values in brackets)")
    print(f"{'':<27}{'Real':>7}" + "".join(f"{model:>17}" for model in MODELS))
    print("-" * 85)
    for group in rows["group"].unique():
        values = rows[rows["group"] == group]
        line = f"{group:<27}{values['real_share'].iloc[0]:>7.1%}"
        for mean, p in zip(values["random_mean"], values["p_value"]):
            line += f"{f'{mean:.1%} ({p:.3f})':>17}"
        print(line)


if __name__ == "__main__":
    alliances = load_alliances()
    disputes = load_disputes()

    print("Running...")
    rows = []
    with Pool(null_models.PROCESSES) as pool:
        # Uses the same seed as null_models.py, so the random networks are the same ones.
        tasks = []
        for year in YEARS:
            graph = build_network(alliances, disputes, year)
            tasks.append((year, get_sign_matrix(graph), list(graph.nodes)))
        results = pool.starmap(null_models.run_year, tasks, chunksize=1)
        for (year, signs, codes), result in zip(tasks, results):
            result["Real"] = count_triangles(signs)
        yearly = dict(zip(YEARS, results))
        for period, years in PERIODS.items():
            rows += compare(period, yearly, years)

        # The same for remove_blocs.py.
        for bloc, treaties in remove_blocs.BLOCS.items():
            remaining = alliances[~alliances["version4id"].isin(treaties)]
            tasks = []
            for year in YEARS:
                graph = build_network(remaining, disputes, year)
                tasks.append((year, get_sign_matrix(graph)))
            results = pool.starmap(remove_blocs.run_year, tasks, chunksize=1)
            rows += compare("Without " + bloc, dict(zip(YEARS, results)), YEARS)

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_FILE, index=False)
    print()
    print_all_years(table)
    print()
    print_groups(table, "Balanced")
    print()
    print_groups(table, "Conflict balanced")
