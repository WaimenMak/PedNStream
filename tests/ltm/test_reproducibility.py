"""A seeded simulation gives the same results in every process.

Each run happens in a fresh Python process: NumPy's global random generator starts from a
different state in every process, so only separate processes show whether a run is seeded.
"""

import os
import subprocess
import sys
import textwrap

import pytest

SCENARIO = """
    network:
      origin_nodes: [0]
      destination_nodes: [3]
      adjacency_matrix: [[0,1,0,0],[1,0,1,1],[0,1,0,1],[0,1,1,0]]
    simulation:
      simulation_steps: 100
      unit_time: 1
      {seed}
    default_link:
      length: 10
      width: 2
      free_flow_speed: 1.1
      k_critical: 2
      k_jam: 6
    demand:
      origin_0:
        pattern: {pattern}
        base_lambda: 1
        peak_lambda: 4
"""

# Prints a hash of the demand and of every link time series of the finished run.
RUN = """
import hashlib, sys, warnings
import numpy as np
import pednstream as ps

warnings.simplefilter("ignore")
simulation = ps.Simulation.from_configs(ps.load_config(sys.argv[1]))
simulation.run()
digest = hashlib.sha256(np.asarray(simulation.network.nodes[0].demand).tobytes())
print("demand", digest.hexdigest())
for link in simulation.network.links.values():
    for name in ("inflow", "outflow", "num_pedestrians", "density", "speed"):
        digest.update(np.asarray(getattr(link, name)).tobytes())
print("run", digest.hexdigest())
"""


def run_in_new_process(yaml_path) -> dict:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    result = subprocess.run([sys.executable, "-c", RUN, str(yaml_path)],
                            capture_output=True, text=True, env=env, check=True)
    lines = [line.split() for line in result.stdout.splitlines() if line.startswith(("demand ", "run "))]
    return dict(lines)


def write_scenario(folder, pattern, seed="seed: 0"):
    path = folder / f"{pattern}.yaml"
    path.write_text(textwrap.dedent(SCENARIO.format(pattern=pattern, seed=seed)))
    return path


@pytest.mark.parametrize("pattern", ["constant", "multi_peaks", "gaussian_peaks"])
def test_seeded_run_is_identical_in_separate_processes(tmp_path, pattern):
    path = write_scenario(tmp_path, pattern)
    first, second = run_in_new_process(path), run_in_new_process(path)
    assert first["demand"] == second["demand"]
    assert first["run"] == second["run"]


def test_run_without_seed_works(tmp_path):
    result = run_in_new_process(write_scenario(tmp_path, "constant", seed=""))
    assert set(result) == {"demand", "run"}
