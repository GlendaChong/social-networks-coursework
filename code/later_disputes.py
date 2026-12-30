"""Test whether more balanced years are followed by fewer new disputes."""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from balance import balanced_share, count_triangles, get_sign_matrix
from build_network import build_network
from load_data import DATA_FOLDER, load_alliances, load_disputes
from null_models import PROCESSES, SEED, SHUFFLE_RUNS, YEARS, shuffle_signs

RESULTS_FOLDER = Path(__file__).parent.parent / "results"


def get_score(year, signs):
    """Return how much less unbalanced the real network is than its shuffled versions."""
    rng = np.random.default_rng([SEED, year])
    real = 1 - balanced_share(count_triangles(signs))
    shuffled = [
        1 - balanced_share(count_triangles(shuffle_signs(signs, rng)))
        for run in range(SHUFFLE_RUNS)
    ]
    return 1 - real / np.mean(shuffled)


def get_dispute_rates(disputes):
    """Return the new serious disputes per 100 states, for every year."""
    # The file has one row per country, so first make one row per dispute.
    by_dispute = disputes.groupby("dispnum").agg({"styear": "min", "hostlev": "max"})
    serious = by_dispute[by_dispute["hostlev"] >= 3]
    new_disputes = serious.groupby("styear").size()

    members = pd.read_csv(DATA_FOLDER / "system2024.csv")
    states = members.groupby("year")["ccode"].nunique()
    return 100 * new_disputes / states


def standardise(column):
    """Rescale a column so that 1 means one standard deviation above its mean."""
    return (column - column.mean()) / column.std()


def fit(formula, table):
    """Fit a regression whose errors allow for nearby years being alike (Newey-West)."""
    return smf.ols(formula, table).fit(
        cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": True}, use_t=True
    )


def make_row(test, model):
    """Return the numbers for the score from one regression."""
    low, high = model.conf_int().loc["score"]
    return {
        "test": test,
        "years": int(model.nobs),
        "coefficient": round(model.params["score"], 3),
        "low": round(low, 3),
        "high": round(high, 3),
        "p_value": round(model.pvalues["score"], 3),
        "r_squared": round(model.rsquared, 3),
    }


def print_table(summary):
    """Print the summary as a table."""
    print(f"{'Test':<18}{'Years':>6}{'Coefficient':>13}{'95% interval':>20}{'p-value':>9}{'R²':>8}")
    print("-" * 74)
    for i, row in summary.iterrows():
        interval = f"{row['low']:.3f} to {row['high']:.3f}"
        print(f"{row['test']:<18}{row['years']:>6}{row['coefficient']:>13.3f}{interval:>20}{row['p_value']:>9.3f}{row['r_squared']:>8.3f}")


if __name__ == "__main__":
    alliances = load_alliances()
    disputes = load_disputes()

    tasks = []
    for year in YEARS:
        graph = build_network(alliances, disputes, year)
        tasks.append((year, get_sign_matrix(graph)))
    print("Running...")
    with Pool(PROCESSES) as pool:
        scores = pool.starmap(get_score, tasks, chunksize=1)

    rates = get_dispute_rates(disputes)
    table = pd.DataFrame({"score": scores}, index=pd.Index(YEARS, name="year"))
    table["rate"] = rates.reindex(table.index)
    table["next_rate"] = rates.reindex(table.index + 1).to_numpy()
    table.to_csv(RESULTS_FOLDER / "later_disputes_yearly.csv")

    # Test 1: does this year's score predict next year's rate?
    levels = table.copy()
    levels["score"] = standardise(levels["score"])
    levels["trend"] = levels.index - 1946
    levels["after_1991"] = (levels.index > 1991).astype(int)
    levels_model = fit("next_rate ~ score + rate + trend + after_1991", levels)

    # Test 2: the same question, using the change from one year to the next.
    changes = table.diff().dropna()
    changes["score"] = standardise(changes["score"])
    changes_model = fit("next_rate ~ score + rate", changes)

    summary = pd.DataFrame([
        make_row("Levels", levels_model),
        make_row("Yearly changes", changes_model),
    ])
    summary.to_csv(RESULTS_FOLDER / "later_disputes.csv", index=False)
    print()
    print_table(summary)
