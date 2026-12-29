"""Load the two Correlates of War files used in this project."""
from pathlib import Path

import pandas as pd

# The data folder sits next to the code folder.
DATA_FOLDER = Path(__file__).parent.parent / "data"


def load_alliances():
    """Return the alliances table: each row is one pair of countries, in one alliance, in one year."""
    return pd.read_csv(DATA_FOLDER / "alliance_v4.1_by_dyad_yearly.csv")


def load_disputes():
    """Return the disputes table: each row is one country taking part in one dispute."""
    return pd.read_csv(DATA_FOLDER / "MIDB 5.0.csv")


if __name__ == "__main__":
    alliances = load_alliances()
    print("Alliances:", len(alliances), "rows")
    print(list(alliances.columns))

    disputes = load_disputes()
    print("Disputes:", len(disputes), "rows")
    print(list(disputes.columns))
