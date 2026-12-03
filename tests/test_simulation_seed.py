from pathlib import Path

import numpy as np
import yaml

from pednstream.utils.network_env_generator import NetworkEnvGenerator


def test_yaml_seed_repeats_interleaved_simulations(tmp_path):
    example = Path(__file__).resolve().parents[1] / "data" / "od_flow_example"
    config = yaml.safe_load((example / "sim_params.yaml").read_text())
    config["simulation"].update(seed=0, simulation_steps=40)
    config["simulation"]["path_finder"].update(k_paths=3, std_dev=0.1)
    config["default_link"].update(speed_noise_std=0.05, activity_probability=0.2)
    del config["controllers"]
    config["network"]["origin_nodes"].append(4)
    config["od_flows"]["4_5"] = 30
    config["demand"]["origin_1"]["pattern"] = "multi_peaks"
    config["demand"]["origin_4"] = config["demand"]["origin_1"].copy()
    config_path = tmp_path / "sim_params.yaml"
    config_path.write_text(yaml.safe_dump(config))

    global_state = np.random.get_state()
    env = NetworkEnvGenerator(tmp_path)
    first = env.create_network(verbose=False)
    second = env.create_network(verbose=False)
    config["simulation"]["seed"] = 1
    config_path.write_text(yaml.safe_dump(config))
    different = NetworkEnvGenerator(tmp_path).create_network(verbose=False)

    for step in range(1, first.simulation_steps):
        first.network_loading(step)
        different.network_loading(step)
        second.network_loading(step)

    np.testing.assert_equal(np.random.get_state(), global_state)
    for node in first.origin_nodes:
        np.testing.assert_array_equal(
            first.nodes[node].demand, second.nodes[node].demand
        )
    assert not np.array_equal(first.nodes[1].demand, first.nodes[4].demand)
    assert not np.array_equal(first.nodes[1].demand, different.nodes[1].demand)

    for node, first_node in first.nodes.items():
        assert first_node.node_turn_probs == second.nodes[node].node_turn_probs
        np.testing.assert_array_equal(
            first_node.turning_fractions, second.nodes[node].turning_fractions
        )
    assert first.nodes[1].node_turn_probs != different.nodes[1].node_turn_probs

    for pair, first_link in first.links.items():
        second_link = second.links[pair]
        for field in (
            "speed",
            "density",
            "inflow",
            "outflow",
            "sending_flow",
            "receiving_flow",
        ):
            np.testing.assert_array_equal(
                getattr(first_link, field), getattr(second_link, field)
            )
