"""Load a scenario configuration and look at what it gives (moved here from pednstream/utils/config.py).

``load_config`` reads and validates the YAML file, picks up the optional data files next to
it (adjacency matrix, link lengths, node positions), and returns the two configuration
dataclasses a Simulation is built from.

Run it from the repository root:
    venv/bin/python examples/load_configuration.py
"""

from pathlib import Path

import pednstream as ps

SCENARIO = Path(__file__).resolve().parent.parent / "data" / "delft" / "sim_params.yaml"


def main():
    configs = ps.load_config(SCENARIO)
    print(type(configs))                # dict
    print(type(configs["network"]))     # NetworkConfig: topology
    print(type(configs["simulation"]))  # SimulationConfig: parameters of the run


if __name__ == "__main__":
    main()
