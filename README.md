# social-networks-coursework

Code and results for a UCL COMP0123 coursework project.

## Motivation

States form alliances for security, but they also come into conflict with each other. Structural balance theory suggests that these relationships should follow a pattern: the friend of a friend should be a friend, and the enemy of an enemy should be a friend. Real alliances do not always work this way. Greece and Turkey, for example, are both members of NATO but have been in dispute with each other.

A high level of balance does not mean much by itself, because alliances are far more common than disputes.

## Research Question

**Between 1946 and 2012, was the network of alliances and disputes between states more balanced than would be expected by chance?**

States are nodes, alliances are positive links and military disputes are negative links, with one network per year. A triangle of three states is balanced if it has three alliances, or one alliance and two disputes.

**Answer:** yes, but how much more depends on what "chance" means. In the real networks, 97.20% of triangles are balanced. The random networks average:

| Random networks | Balanced triangles |
|---|---|
| Signs shuffled: the same links, with alliances and disputes dealt out at random | 86.23% |
| Degrees kept: each state keeps its number of allies and opponents | 96.14% |
| Regions kept: each state keeps its number of allies and opponents in every region | 97.06% |

The last gap is very small, and it isn't the same in both periods. Against "regions kept", the real network is more balanced from 1946 to 1991, but slightly less balanced from 1992 to 2012.

## Setup

**1. Install the Python packages.** The code was tested with Python 3.11.

```
pip install numpy pandas networkx matplotlib statsmodels
```

**2. Download the data.** The data files are not included, because the [Correlates of War terms](https://correlatesofwar.org/data-sets/) don't allow them to be shared without written permission. Make a folder called `data` in this folder. Download and unzip these files, then put the four CSV files in `data`, keeping their names:

| File needed | Dataset page | Download |
|---|---|---|
| `alliance_v4.1_by_dyad_yearly.csv` | [Formal Alliances v4.1](https://correlatesofwar.org/data-sets/formal-alliances/) | [version4.1_csv.zip](https://correlatesofwar.org/wp-content/uploads/version4.1_csv.zip) |
| `MIDB 5.0.csv` | [Militarized Interstate Disputes v5.0](https://correlatesofwar.org/data-sets/mids/) | [MID-5-Data-and-Supporting-Materials.zip](https://correlatesofwar.org/wp-content/uploads/MID-5-Data-and-Supporting-Materials.zip) |
| `system2024.csv` | [State System Membership v2024](https://correlatesofwar.org/data-sets/state-system-membership/) | [System2024.zip](https://correlatesofwar.org/wp-content/uploads/System2024.zip) |
| `dyadic_mid_4.03.csv` | [Dyadic MID v4.03](https://correlatesofwar.org/data-sets/mids/) | [dyadic_mid_4.03_update.zip](https://correlatesofwar.org/wp-content/uploads/dyadic_mid_4.03_update.zip) |

## Running the scripts

Run each script from this folder, in this order. For example:

```
python code/load_data.py
```

| Script | What it does |
|---|---|
| `load_data.py` | Loads the alliances and disputes |
| `build_network.py` | Builds the network of one year |
| `balance.py` | Counts the four types of triangle |
| `network_properties.py` | Measures the size and shape of the network |
| `null_models.py` | Compares the balance with the three kinds of random network |
| `remove_blocs.py` | Repeats the comparison without each large alliance bloc |
| `triangle_details.py` | Compares each type of triangle with chance, by period and without each bloc |
| `strong_weak.py` | Compares how often the allies of a state are in dispute, for strong and weak alliances |
| `strength_details.py` | Compares strong and weak alliances by period, bloc and region |
| `later_disputes.py` | Tests whether more balanced years are followed by fewer new disputes |
| `robustness.py` | Checks the counting, and repeats the main tests with other settings |
| `dispute_rule.py` | Repeats the main comparison with other rules for pairs that are both allied and in dispute |
| `other_numbers.py` | Works out the other numbers quoted in the report |
| `figures.py` | Draws the six figures |

`robustness.py`, `other_numbers.py` and `figures.py` read files that earlier scripts save, so run them last. The random seed is fixed at 123, so running the scripts again gives the same results.

## Where each result comes from

All files are saved in `results`.

| Report | Script | File |
|---|---|---|
| Table 1 | `network_properties.py` | `network_properties.csv` |
| Tables 2, 3 and 4 | `triangle_details.py` | `triangle_details.csv` |
| Table 5 | `strength_details.py` | `strength_balance.csv` and `strength_conflict_rates.csv` |
| Tables A1 and A2 | `strength_details.py` | `strength_conflict_rates.csv` |
| Table B1, checked against the data | `other_numbers.py` | `other_numbers.csv` |
| Tables C1 and C2 | `strength_details.py` | `strength_balance.csv` |
| Table D1 | `later_disputes.py` | `later_disputes.csv` |
| Figure 1 | `figures.py` | `triangle_types.png` |
| Figure 2 | `figures.py` | `yearly_networks.png` |
| Figure 3 | `figures.py` | `network_1980.png` |
| Figure 4 | `figures.py` | `degree_distribution.png` |
| Figure 5 | `figures.py` | `balance_against_chance.png` |
| Figure 6 | `figures.py` | `later_disputes.png` |
| Section 3.7, counting checks | `robustness.py` | printed on the screen only |
| Section 4.1, main result | `null_models.py` | `null_models.csv` and `null_models_yearly.csv` |
| Section 4.2, blocs removed | `remove_blocs.py` | `remove_blocs.csv` |
| Section 4.2, other settings | `robustness.py` | `robustness_networks.csv` |
| Section 4.3 | `strong_weak.py` | `strong_weak.csv` |
| Section 4.4 | `later_disputes.py` | `later_disputes.csv` and `later_disputes_yearly.csv` |
| Section 4.4, other settings | `robustness.py` | `robustness_later_disputes.csv` |
| Section 6.2, other rules for allies in dispute | `dispute_rule.py` | `dispute_rule.csv` |
| Other numbers in the text | `other_numbers.py` | `other_numbers.csv` |
