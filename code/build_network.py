"""Build the network of alliances (+1) and disputes (-1) between states for one year."""
import networkx as nx
from load_data import load_alliances, load_disputes

def get_allied_pairs(alliances, year):
    """Return the set of pairs of states that were allied in the given year."""
    rows = alliances[alliances["year"] == year]
    pairs = set()
    for a, b in zip(rows["ccode1"], rows["ccode2"]):
        if a != b:
            pairs.add((min(a, b), max(a, b)))
    return pairs


def add_dates(disputes):
    """Return a copy of the disputes with start and end dates as numbers, e.g. 19800131."""
    disputes = disputes.copy()
    # -9 means unknown: use the earliest possible start and the latest possible end.
    start_month = disputes["stmon"].replace(-9, 1)
    start_day = disputes["stday"].replace(-9, 1)
    end_month = disputes["endmon"].replace(-9, 12)
    end_day = disputes["endday"].replace(-9, 31)
    disputes["start"] = disputes["styear"] * 10000 + start_month * 100 + start_day
    disputes["end"] = disputes["endyear"] * 10000 + end_month * 100 + end_day
    return disputes

def get_dispute_pairs(disputes, year):
    """Return the set of pairs of states on opposite sides of a serious dispute that year."""
    active = disputes[(disputes["styear"] <= year) & (disputes["endyear"] >= year)]
    active = add_dates(active)
    # Cut the dates to this year, so that states must overlap within it.
    active["start"] = active["start"].clip(lower=year * 10000 + 101)
    active["end"] = active["end"].clip(upper=year * 10000 + 1231)

    # Match every state in a dispute with every other state in the same dispute.
    both = active.merge(active, on="dispnum", suffixes=("_a", "_b"))
    opposite_sides = both["sidea_a"] != both["sidea_b"]
    used_force = (both["hostlev_a"] >= 3) | (both["hostlev_b"] >= 3)
    overlap = (both["start_a"] <= both["end_b"]) & (both["start_b"] <= both["end_a"])
    both = both[opposite_sides & used_force & overlap]

    pairs = set()
    for a, b in zip(both["ccode_a"], both["ccode_b"]):
        if a != b:
            pairs.add((min(a, b), max(a, b)))
    return pairs


def build_network(alliances, disputes, year):
    """Return the signed network for one year. Each edge has a sign of +1 or -1."""
    graph = nx.Graph()
    for a, b in get_allied_pairs(alliances, year):
        graph.add_edge(a, b, sign=1)
    # Disputes go in second, so they replace the alliance when a pair has both.
    for a, b in get_dispute_pairs(disputes, year):
        graph.add_edge(a, b, sign=-1)
    return graph


def count_signs(graph):
    """Return the number of alliances and the number of disputes in a network."""
    signs = [sign for a, b, sign in graph.edges(data="sign")]
    return signs.count(1), signs.count(-1)


if __name__ == "__main__":
    year = 1980
    alliances = load_alliances()
    disputes = load_disputes()

    allied_pairs = get_allied_pairs(alliances, year)
    dispute_pairs = get_dispute_pairs(disputes, year)
    print("Year:", year)
    print("Allied pairs:", len(allied_pairs))
    print("Dispute pairs:", len(dispute_pairs))
    print("Pairs in both:", len(allied_pairs & dispute_pairs))

    graph = build_network(alliances, disputes, year)
    positive, negative = count_signs(graph)
    print("Network:", graph.number_of_nodes(), "states,",
          positive, "alliances,", negative, "disputes")
