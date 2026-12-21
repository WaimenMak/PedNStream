"""Run a pedestrian simulation on the street network of Delft with the Simulation API.

A scenario is a folder with:
    sim_params.yaml       network (origins, destinations), simulation, default_link, demand, ...
    adj_matrix.npy        adjacency matrix (or `network.adjacency_matrix` in the YAML)
    edge_distances.pkl    optional: link lengths {(i, j): metres}
    node_positions.json   optional: node positions for plots {"node_id": [x, y]}

Everything comes from a single import, and the workflow is always the same:
    import pednstream as ps
    1. ps.load_config(yaml)          -> {"network": NetworkConfig, "simulation": SimulationConfig}
    2. ps.Simulation.from_configs()  -> builds the network, demand, OD flows and routes
    3. simulation.run()              -> simulates every time step (or step() one at a time)
    4. ps.viz.RunData                -> the results as arrays: save them, plot them, animate them
       (ps.OutputHandler instead writes them as JSON and CSV files, see step 4a)

Visualisation is optional: steps 1-3 never need it, so the simulation also runs on headless
systems. With --live a window shows the density while the simulation runs; it is drawn by a
separate process, so the simulation does not slow down.

Run it from the repository root:
    venv/bin/python examples/delft_simulation.py           # save results and figures
    venv/bin/python examples/delft_simulation.py --live    # also watch the run live
Results are written to outputs/delft_simulation/.
"""

import argparse
import contextlib
import time
from pathlib import Path

import numpy as np

import pednstream as ps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCENARIO = PROJECT_ROOT / "data" / "delft" / "sim_params.yaml"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "delft_simulation"


def main(live: bool = False):
    # Show PedNStream's messages: INFO gives a few lines per run (demand per origin, routes,
    # run time). "DEBUG" also shows per-step events but slows long runs; file="run.log"
    # also writes them to a file. Or set `log_level` in the simulation section of the YAML.
    ps.configure_logging("INFO")

    # 1. Load the scenario. The YAML is validated, and the optional data files in the same
    #    folder (adjacency matrix, link lengths, node positions) are picked up.
    configs = ps.load_config(SCENARIO)

    # Parameters can be changed before the simulation is built, for example:
    #     configs["simulation"].simulation_steps = 200
    #     configs["simulation"].assign_flows_type = "optimal"   # LP node model
    #     configs["simulation"].seed = 7
    #     # Route choice (simulation.path_finder) is a PathFinderParams; copy it with new values:
    #     configs["simulation"].path_finder = dataclasses.replace(
    #         configs["simulation"].path_finder, k_paths=3, temp=5)   # needs `import dataclasses`

    # 2. Build the simulation: network, demand of every origin, OD flows and routes.
    simulation = ps.Simulation.from_configs(configs)
    network = simulation.network
    print(
        f"Network: {len(network.nodes)} nodes, {len(network.links)} links | "
        f"{len(simulation.origin_nodes)} origins, {len(simulation.destination_nodes)} destinations | "
        f"{simulation.simulation_steps} steps of {simulation.unit_time} s"
    )

    # 3. Run. run() simulates all steps; run(until=t) stops after step t, and step()
    #    advances one step, so you can inspect or change the network in between:
    #         while simulation.time_step < simulation.simulation_steps:
    #             simulation.step()
    #             ...  # e.g. network.links[(i, j)].front_gate_width = 0.5
    #    Optional live view: every 5th step is sent to a viewer window, redrawn at most
    #    10 times per second. The window stays open after the run until you close it.
    viewer = ps.viz.LiveViewer(metric="density", every=5, max_fps=10) if live else None
    with viewer or contextlib.nullcontext():
        if viewer is not None:
            simulation.add_observer(viewer)
        start = time.perf_counter()
        simulation.run()
        print(f"Simulated {simulation.time_step} steps in {time.perf_counter() - start:.1f} s")

    # 4. The results as arrays: one (time steps, links) array per metric (density, link_flow,
    #    speed, num_pedestrians, inflow, outflow, travel_time, gate widths, ...).
    data = ps.viz.RunData.from_simulation(simulation)
    # entered / arrived are None only for a network without origins / destinations.
    assert data.entered is not None and data.arrived is not None
    on_network = data.total_on_network()
    busiest_step = int(np.argmax(on_network))
    print(
        f"Pedestrians: {data.entered[-1].sum():.0f} entered, {data.arrived[-1].sum():.0f} arrived, "
        f"{on_network[-1]:.0f} still walking | most on the network at step {busiest_step} "
        f"({on_network[busiest_step]:.0f})"
    )

    # 4a. Save them: a compact run.npz (json_export=True also writes the older JSON files).
    #     Load them later, without simulating again, with ps.viz.RunData.load(OUTPUT_DIR).
    data.save(OUTPUT_DIR / "run.npz")
    print(f"Results saved to {OUTPUT_DIR / 'run.npz'}")
    #     For readable files instead (link_data.json, node_data.json, network_params.json and
    #     time_series.csv, steps 0..simulation.time_step), use ps.OutputHandler. It writes one
    #     link at a time through a memory buffer of buffer_size bytes (default 1 MiB), so even
    #     large networks need little extra memory. RunData.load reads that folder too:
    #         output = ps.OutputHandler(base_dir=OUTPUT_DIR, simulation_dir="files",
    #                                   buffer_size=4 * 1024 * 1024)
    #         output.save_network_state(simulation)   # the three JSON files
    #         output.save_time_series(simulation)     # time_series.csv

    # 4b. Plots. Nothing is shown unless show=True; save= writes the file (type from the
    #     extension). Colours, ranges, nodes and how a street's two directions are combined
    #     can all be set, e.g. cmap="viridis", vmin=0, vmax="auto", direction="sum".
    ps.viz.plot_network(data, busiest_step, metric="density", direction="max",
                        save=OUTPUT_DIR / f"density_step_{busiest_step}.png")
    ps.viz.plot_od_paths(data, legend=False, save=OUTPUT_DIR / "od_paths.png")
    ps.viz.plot_totals(data, save=OUTPUT_DIR / "pedestrians.png")
    ps.viz.plot_link_series(data, save=OUTPUT_DIR / "busiest_links.png")

    # 4c. Animation. every=5 draws every 5th step, fps=12 plays 12 frames per second:
    #     here (steps + 1) / 5 frames lasting about 12 s. Save as .gif, .html or .mp4 (ffmpeg).
    start = time.perf_counter()
    ps.viz.animate_network(data, metric="density", every=5, fps=12, vmax="auto",
                           save=OUTPUT_DIR / "density.gif")
    print(f"Figures and animation saved to {OUTPUT_DIR} ({time.perf_counter() - start:.1f} s for the GIF)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--live", action="store_true", help="show the density live while the simulation runs")
    main(live=parser.parse_args().live)
