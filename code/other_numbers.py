"""Work out the other numbers quoted in the report that no table or figure shows."""
from multiprocessing import Pool
from pathlib import Path

import null_models  # comes before numpy, because it sets the number of threads
import networkx as nx
import numpy as np
import pandas as pd

from balance import count_triangles, get_sign_matrix
from build_network import build_network, count_signs
from later_disputes import fit, standardise
from load_data import DATA_FOLDER, load_alliances, load_disputes
from null_models import PROCESSES, SEED, SWAP_RUNS, YEARS, get_region, swap_links
from strength_details import get_rates, run_all_years
from strong_weak import count_ally_pairs, split_alliances
from triangle_details import get_measures

RESULTS_FOLDER = Path(__file__).parent.parent / "results"
YUGOSLAVIA = 345

# Table A3: dispute number, year, the two states, a state allied with both, and the strength.
EXAMPLES = [
    (4156, 2000, "Guyana", 110, "Suriname", 115, "Brazil", 140, "strong"),
    (4627, 2012, "Greece", 350, "Turkey", 640, "USA", 2, "strong"),
    (4614, 2012, "UK", 200, "Spain", 230, "France", 220, "strong"),
    (4688, 2012, "Syria", 652, "Jordan", 663, "Oman", 698, "weak"),
]


def make_row(topic, number, value, out_of=None):
    """Return one line of the results. For a count, out_of is the total it is part of."""
    return {"topic": topic, "number": number, "value": value, "out_of": out_of}


def build_all_years(alliances, disputes):
    """Return the network of every year."""
    return {year: build_network(alliances, disputes, year) for year in YEARS}


# ---------- Numbers from the real networks ----------

def get_sizes(networks):
    """Count the states and links, and the disputed pairs that were allied in another year."""
    rows = []
    for name, graphs in networks.items():
        states = set()
        for graph in graphs.values():
            states.update(graph.nodes)
        links = sum(count_signs(graph)[0] for graph in graphs.values())
        rows.append(make_row("Size", f"Different states, {name} network", len(states)))
        rows.append(make_row("Size", f"Alliance links, {name} network", links))

    pairs = {1: set(), -1: set()}
    for graph in networks["whole"].values():
        for a, b, sign in graph.edges(data="sign"):
            pairs[sign].add((min(a, b), max(a, b)))
    both = pairs[1] & pairs[-1]
    rows.append(make_row("Size", "Disputed pairs also allied in another year", len(both), len(pairs[-1])))
    return rows


def get_region_shares(graphs):
    """Return the share of alliances and of disputes that are between states in one region."""
    rows = []
    for name, wanted in (("alliance", 1), ("dispute", -1)):
        same_region = [
            get_region(a) == get_region(b)
            for graph in graphs.values()
            for a, b, sign in graph.edges(data="sign")
            if sign == wanted
        ]
        rows.append(make_row("Regions", f"Share of {name} links within a region", np.mean(same_region)))
    return rows


def get_camps(graphs):
    """Find the years that split into two camps, and the disputes inside a chain of alliances."""
    camp_years = []
    inside = 0
    disputes = 0
    for year, graph in graphs.items():
        # Give every state the number of its group. A chain of alliances joins a whole group.
        allies = nx.Graph()
        allies.add_nodes_from(graph.nodes)
        allies.add_edges_from((a, b) for a, b, sign in graph.edges(data="sign") if sign == 1)
        group_of = {}
        for number, group in enumerate(nx.connected_components(allies)):
            for state in group:
                group_of[state] = number

        opposed = [(group_of[a], group_of[b]) for a, b, sign in graph.edges(data="sign") if sign == -1]
        year_inside = sum(a == b for a, b in opposed)
        inside += year_inside
        disputes += len(opposed)
        # Two camps: no dispute inside a group, and the groups can be put on two opposing sides.
        if year_inside == 0 and nx.is_bipartite(nx.Graph(opposed)):
            camp_years.append(year)
    names = ", ".join(str(year) for year in camp_years)
    return [
        make_row("Camps", f"Years that split into two camps ({names})", len(camp_years), len(graphs)),
        make_row("Camps", "Disputes between states joined by a chain of alliances", inside, disputes),
        make_row("Camps", "Share of disputes joined by a chain of alliances", inside / disputes),
    ]


def get_yugoslavia(graph, disputes):
    """Count Yugoslavia's opponents in 2000 and the +-- triangles they make with it."""
    opponents = [state for state in graph[YUGOSLAVIA] if graph[YUGOSLAVIA][state]["sign"] == -1]
    # Every pair of its opponents that are allies makes one +-- triangle.
    among_opponents = count_signs(graph.subgraph(opponents))[0]
    all_triangles = count_triangles(get_sign_matrix(graph))[2]

    # Dispute 4186 is the one it had with the most states that year.
    sides = disputes[disputes["dispnum"] == 4186].set_index("ccode")["sidea"]
    in_one_dispute = (sides != sides[YUGOSLAVIA]).sum()
    return [
        make_row("Yugoslavia", "Opponents in 2000", len(opponents)),
        make_row("Yugoslavia", "Opponents in dispute 4186 alone", in_one_dispute),
        make_row("Yugoslavia", "+-- triangles in 2000 that include it", among_opponents, all_triangles),
    ]


def get_examples(networks, disputes):
    """Check the four disputes in Table A3 and return how far each one went."""
    rows = []
    for number, year, name_a, a, name_b, b, name_ally, ally, strength in EXAMPLES:
        records = disputes[disputes["dispnum"] == number]
        graph = networks[strength][year]
        signs = [graph[a][b]["sign"], graph[a][ally]["sign"], graph[b][ally]["sign"]]
        if set(records["ccode"]) != {a, b} or signs != [-1, 1, 1]:
            raise ValueError(f"Dispute {number} doesn't match the network")
        label = f"Dispute {number}, {year}: {name_a} and {name_b}, {strength} allies of {name_ally}, hostility level"
        rows.append(make_row("Table A3", label, records["hostlev"].max()))
    return rows


# ---------- Disputes without an exact day ----------

def use_narrowest_dates(disputes):
    """Fill in unknown days so that each dispute is as short as possible."""
    disputes = disputes.copy()
    first_of_month = pd.to_datetime({"year": disputes["styear"], "month": disputes["stmon"], "day": 1})
    last_day = first_of_month.dt.days_in_month
    one_month = (disputes["styear"] == disputes["endyear"]) & (disputes["stmon"] == disputes["endmon"])

    # The latest possible start is the last day of the month, but not after a known end.
    known_end = one_month & (disputes["endday"] != -9)
    latest_start = last_day.where(~known_end, disputes["endday"])
    disputes["stday"] = disputes["stday"].where(disputes["stday"] != -9, latest_start)
    # The earliest possible end is the 1st of the month, but not before the start.
    earliest_end = disputes["stday"].where(one_month, 1)
    disputes["endday"] = disputes["endday"].where(disputes["endday"] != -9, earliest_end)
    return disputes


def get_conflict_rate(graphs):
    """Return the share of pairs of allies that are in dispute, over all years."""
    signs = [get_sign_matrix(graph) for graph in graphs.values()]
    conflicts = sum(count_triangles(year_signs)[1] for year_signs in signs)
    return conflicts / sum(count_ally_pairs(year_signs) for year_signs in signs)


def check_dates(tables, networks, disputes):
    """Compare the conflict rates with the longest and the shortest possible dates."""
    used = disputes[(disputes["endyear"] >= 1946) & (disputes["styear"] <= 2012)]
    unknown = ((used["stday"] == -9) | (used["endday"] == -9)).sum()
    rows = [make_row("Dates", "Dispute records without an exact day", unknown, len(used))]
    narrow = use_narrowest_dates(used)
    for strength in ("strong", "weak"):
        narrow_graphs = build_all_years(tables[strength], narrow)
        for name, graphs in (("longest", networks[strength]), ("shortest", narrow_graphs)):
            label = f"Conflict rate, {strength}, {name} dates"
            rows.append(make_row("Dates", label, get_conflict_rate(graphs)))
    return rows


# ---------- Later disputes, counting pairs of states ----------

def check_dispute_pairs(disputes):
    """Repeat the tests of later_disputes.py, counting the pairs of states in new disputes."""
    by_dispute = disputes.groupby("dispnum").agg(
        year=("styear", "min"), hostility=("hostlev", "max"),
        side_a=("sidea", "sum"), states=("sidea", "size"),
    )
    serious = by_dispute[by_dispute["hostility"] >= 3]
    # Every state on side A faces every state on the other side.
    pairs = (serious["side_a"] * (serious["states"] - serious["side_a"])).groupby(serious["year"]).sum()
    states = pd.read_csv(DATA_FOLDER / "system2024.csv").groupby("year")["ccode"].nunique()
    rates = 100 * pairs / states

    table = pd.read_csv(RESULTS_FOLDER / "later_disputes_yearly.csv", index_col="year")[["score"]]
    table["rate"] = rates.reindex(table.index)
    table["next_rate"] = rates.reindex(table.index + 1).to_numpy()

    levels = table.copy()
    levels["score"] = standardise(levels["score"])
    levels["trend"] = levels.index - 1946
    levels["after_1991"] = (levels.index > 1991).astype(int)
    changes = table.diff().dropna()
    changes["score"] = standardise(changes["score"])

    rows = []
    for test, model in (
        ("levels", fit("next_rate ~ score + rate + trend + after_1991", levels)),
        ("yearly changes", fit("next_rate ~ score + rate", changes)),
    ):
        rows.append(make_row("Later disputes", f"Pairs of states, {test}, coefficient", model.params["score"]))
        rows.append(make_row("Later disputes", f"Pairs of states, {test}, p-value", model.pvalues["score"]))
    return rows


# ---------- Numbers from the random networks ----------

def count_links_kept(year, networks):
    """Swap links within regions. Return the links that stay the same and the swaps that succeed."""
    rng = np.random.default_rng([SEED, year, 2])  # different draws from the main analysis
    results = {}
    for name, (signs, codes) in networks.items():
        regions = [get_region(code) for code in codes]
        kept = []
        success_shares = []
        network = signs
        for run in range(SWAP_RUNS):
            network = swap_links(network, regions, rng, success_shares)
            # Every link appears twice in the table of signs.
            kept.append([((signs == sign) & (network == sign)).sum() / 2 for sign in (1, -1)])
        results[name] = {
            "kept": np.mean(kept, axis=0),
            "links": np.array([(signs == 1).sum() / 2, (signs == -1).sum() / 2]),
            "success": np.mean(success_shares),
        }
    return results


def summarise_links_kept(yearly):
    """Add the years together for the share of links kept, and take the middle year for the swaps."""
    rows = []
    for name in yearly[0]:
        kept = sum(result[name]["kept"] for result in yearly) / sum(result[name]["links"] for result in yearly)
        success = np.median([result[name]["success"] for result in yearly])
        rows.append(make_row("Regions kept", f"Share of alliance links unchanged, {name} network", kept[0]))
        rows.append(make_row("Regions kept", f"Share of dispute links unchanged, {name} network", kept[1]))
        rows.append(make_row("Regions kept", f"Share of swaps that succeed, {name} network", success))
    return rows


def count_unbalanced_years(tasks, results):
    """Count the years with more ++- triangles than the average random network."""
    rows = []
    for model in ("Degrees kept", "Regions kept"):
        higher = [
            count_triangles(signs)[1] > result[model][:, 1].mean()
            for (year, signs, codes), result in zip(tasks, results)
        ]
        rows.append(make_row("Years", f"More ++- triangles than {model.lower()}", sum(higher), len(higher)))
    return rows


def get_excess(real, random, measure):
    """Return the real share minus the average random share in one year."""
    # A network without any triangle of this kind has no share, which numpy calls nan.
    shares = get_measures(random[:, :4])[measure]
    shares = shares[~np.isnan(shares)]
    if len(shares) == 0:
        return np.nan
    return get_measures(real[:4])[measure] - shares.mean()


def count_strength_years(yearly):
    """Count the years in which strong alliances have the lower conflict rate or the higher balance."""
    rows = []
    for pairs in ("all", "same region", "different regions"):
        for period, last_year in (("1946-2012", 2012), ("1946-1991", 1991)):
            years = [year for year in YEARS if year <= last_year]
            strong = np.array([get_rates(yearly[year]["Real", "strong"])[pairs] for year in years])
            weak = np.array([get_rates(yearly[year]["Real", "weak"])[pairs] for year in years])
            label = f"{pairs}, {period}"
            rows.append(make_row("Years", f"Strong conflict rate lower, {label}", (strong < weak).sum(), len(years)))
            rows.append(make_row("Years", f"Conflict rates equal, {label}", (strong == weak).sum(), len(years)))

    for model in ("Signs shuffled", "Degrees kept"):
        for measure in ("Balanced", "Conflict balanced"):
            excess = {}
            for strength in ("strong", "weak"):
                excess[strength] = np.array([
                    get_excess(yearly[year]["Real", strength], yearly[year][model, strength], measure)
                    for year in YEARS
                ])
            usable = ~np.isnan(excess["strong"]) & ~np.isnan(excess["weak"])
            higher = (excess["strong"] > excess["weak"])[usable].sum()
            name = "all triangles" if measure == "Balanced" else "conflict triangles"
            label = f"Strong excess balance higher, {name}, {model.lower()}"
            rows.append(make_row("Years", label, higher, usable.sum()))
            if measure == "Conflict balanced":
                rows += split_strength_years(excess, usable, model)
    return rows


def split_strength_years(excess, usable, model):
    """Split the conflict triangle count into periods, and look at 1965-1974 on its own."""
    years = np.array(YEARS)
    strong_higher = excess["strong"] > excess["weak"]
    weak_higher = excess["weak"] > excess["strong"]
    cold_war = usable & (years <= 1991)
    decade = usable & (years >= 1965) & (years <= 1974)
    rest = cold_war & ~decade
    name = f"excess balance higher, conflict triangles, {model.lower()}"
    rows = []
    for label, higher, chosen in (
        (f"Strong {name}, 1946-1991", strong_higher, cold_war),
        (f"Strong {name}, 1992-2012", strong_higher, usable & (years > 1991)),
        (f"Weak {name}, 1965-1974", weak_higher, decade),
        (f"Weak {name}, rest of 1946-1991", weak_higher, rest),
    ):
        rows.append(make_row("Years", label, (higher & chosen).sum(), chosen.sum()))
    return rows


def get_same_region_pairs(yearly):
    """Return the share of pairs of allies that are in the same region, for each strength."""
    rows = []
    for strength in ("strong", "weak"):
        total = sum(yearly[year]["Real", strength] for year in YEARS)
        label = f"Share of pairs of allies in the same region, {strength}"
        rows.append(make_row("Regions", label, total[5] / total[4]))
    return rows


def print_table(table):
    """Print every number, with counts as whole numbers."""
    for topic, rows in table.groupby("topic", sort=False):
        print()
        print(topic)
        print("-" * 104)
        for i, row in rows.iterrows():
            value = f"{row['value']:,.0f}" if row["value"] == int(row["value"]) else f"{row['value']:.4f}"
            if pd.notna(row["out_of"]):
                value += f" of {row['out_of']:,.0f}"
            print(f"{row['number']:<88}{value:>16}")


if __name__ == "__main__":
    np.seterr(invalid="ignore")  # some years have no conflict triangles, so 0 / 0 is expected
    alliances = load_alliances()
    disputes = load_disputes()
    strong, weak = split_alliances(alliances)
    tables = {"whole": alliances, "strong": strong, "weak": weak}
    networks = {name: build_all_years(table, disputes) for name, table in tables.items()}

    main_tasks = []
    kept_tasks = []
    for year in YEARS:
        matrices = {
            name: (get_sign_matrix(graphs[year]), list(graphs[year].nodes))
            for name, graphs in networks.items()
        }
        main_tasks.append((year, *matrices["whole"]))
        kept_tasks.append((year, matrices))

    print("Running...")
    with Pool(PROCESSES) as pool:
        # The first two use the same random networks as null_models.py and strength_details.py.
        main_results = pool.starmap(null_models.run_year, main_tasks, chunksize=1)
        models = ["Degrees kept", "Regions kept", "Signs shuffled"]
        by_strength = run_all_years(alliances, disputes, models, pool)
        kept_results = pool.starmap(count_links_kept, kept_tasks, chunksize=1)

    rows = get_sizes(networks)
    rows += get_region_shares(networks["whole"])
    rows += get_same_region_pairs(by_strength)
    rows += summarise_links_kept(kept_results)
    rows += count_unbalanced_years(main_tasks, main_results)
    rows += count_strength_years(by_strength)
    rows += check_dispute_pairs(disputes)
    rows += check_dates(tables, networks, disputes)
    rows += get_camps(networks["whole"])
    rows += get_yugoslavia(networks["whole"][2000], disputes)
    rows += get_examples(networks, disputes)

    table = pd.DataFrame(rows)
    table["value"] = table["value"].astype(float).round(4)
    table["out_of"] = table["out_of"].astype("Int64")
    table.to_csv(RESULTS_FOLDER / "other_numbers.csv", index=False)
    print_table(table)
