"""Simulation run: a network plus everything that belongs to one run.

The Network holds the topology and the time-series state. A Simulation owns the parts
that only make sense for one run, built from a SimulationConfig: the time horizon, the
origin demand, the OD flows, the path finder, and the time loop.

Typical use::

    from pednstream.utils.config import load_config
    from pednstream.ltm.simulation import Simulation

    simulation = Simulation.from_configs(load_config("sim_params.yaml"))
    simulation.run()

The setup runs in a fixed order: the demand of every origin (in node discovery order),
then the OD flows, then the path finder. The path finder and custom demand patterns draw
from NumPy's global generator, so this order is part of what makes a seeded run
reproducible.

Randomness, with a ``seed`` in the configuration (without one, every run differs):

- the built-in demand patterns draw from one generator per origin, derived from the seed
  (see ``pednstream.ltm.od_manager``), so origins get independent demand;
- everything else (path finder and link noise, custom demand patterns that use
  ``np.random``) uses NumPy's global generator, which the Simulation seeds before anything
  else. The order of those draws decides the results of a seeded run.

Controllers. The configuration can mark two kinds of controllers (the simulation does
not change their settings itself; user code, e.g. a control algorithm, changes them
between steps):

- a controller node, also called a "gater" (``controllers.nodes`` in the YAML file,
  ``NodeConfig.is_controller``): gate control at the node, i.e. the front/back gate widths
  of the links that meet there. ``Simulation.controller_gaters`` lists these nodes; the
  outputs (``utils.output_handler``) save the gate widths of the links around them, and
  ``viz.NetworkLayout.controller_nodes`` holds them for plots.
- a controller link (``controllers.links``, ``LinkConfig.is_controller``): a
  ``link.Separator``, whose corridor width is split with its reverse link through
  ``Separator.separator_width``.

The path finder adds detour paths at its ``controller_nodes``: the controller nodes plus
both ends of every controller link (see ``Simulation._controllers``). So the path
finder's ``controller_nodes`` are not the same list as ``controller_gaters``.
"""

import logging
import time
from dataclasses import asdict
from typing import Callable, Iterable, Optional

import numpy as np

from pednstream.log import set_log_level
from pednstream.ltm.network import Network, NetworkConfig
from pednstream.ltm.od_manager import DemandGenerator, ODManager
from pednstream.ltm.path_finder import PathFinder, PathFinderParams

logger = logging.getLogger(__name__)


class Simulation:
    """One simulation run on a network."""

    def __init__(
        self,
        network_config: NetworkConfig,
        simulation_config,
        demand_patterns: Optional[Iterable[Callable]] = None,
    ):
        """Build the network and prepare the run (demand, OD flows, paths).

        Args:
            network_config (NetworkConfig): topology of the network.
            simulation_config (SimulationConfig): parameters of the run.
            demand_patterns: custom demand functions ``f(origin_id, params) -> ndarray``,
                registered under their function name and selectable with
                ``demand.origin_<id>.pattern`` in the configuration.

        A ``log_level`` in the configuration sets the level of every PedNStream logger
        (process-wide, see ``pednstream.log``).
        """
        self.config = simulation_config
        if getattr(simulation_config, "log_level", None) is not None:
            set_log_level(simulation_config.log_level)
        if simulation_config.seed is not None:
            # Seed NumPy's global generator before any random draw. Built-in demand
            # patterns use their own generators (see od_manager); the path finder, link
            # noise and custom demand patterns draw from this one.
            np.random.seed(simulation_config.seed)
        self.time_step = 0  # last simulated time step
        self._observers: list[Callable] = []

        self.network = Network(network_config)
        self.network.create()
        self.network.allocate(simulation_config.simulation_steps)

        self.demand_generator = DemandGenerator(
            simulation_config.simulation_steps,
            demand_params=simulation_config.demand_params,
            seed=simulation_config.seed,
            params=self.params,
        )
        for func in demand_patterns or []:
            self.demand_generator.register_pattern(func.__name__, func)
        self._assign_demand()

        self.od_manager: Optional[ODManager] = None
        self.path_finder: Optional[PathFinder] = None
        if self.destination_nodes:
            self._init_route_choice()

    @classmethod
    def from_configs(cls, configs: dict, **kwargs) -> "Simulation":
        """Build a Simulation from the output of ``utils.config.build_configs``/``load_config``."""
        return cls(configs["network"], configs["simulation"], **kwargs)

    # ------------------------------------------------------------------
    # Run parameters
    # ------------------------------------------------------------------

    @property
    def simulation_steps(self) -> int:
        """Number of steps of the run."""
        return self.config.simulation_steps

    @property
    def unit_time(self) -> float:
        """Duration of one time step."""
        return self.config.unit_time

    @property
    def origin_nodes(self) -> list:
        """Origin node ids."""
        return list(self.network.config.origin_nodes)

    @property
    def destination_nodes(self) -> list:
        """Destination node ids."""
        return list(self.network.config.destination_nodes)

    @property
    def controller_gaters(self) -> list:
        """Ids of the controller nodes ("gaters", gate control), see the module docstring.

        The ends of controller links (separators) are not included, unlike the path
        finder's ``controller_nodes`` (see _controllers).
        """
        return [node.id for node in self.network.nodes.values() if node.is_controller]

    @property
    def _path_finder_params(self) -> PathFinderParams:
        """Route-choice parameters of the run (defaults when the configuration has none)."""
        params = self.config.path_finder
        return PathFinderParams() if params is None else params

    @property
    def params(self) -> dict:
        """Flat parameter dict of the run, with the path finder values as a dict.

        Custom demand patterns receive this dict as their ``params`` argument.
        """
        config = self.config
        return {
            "simulation_steps": config.simulation_steps,
            "unit_time": config.unit_time,
            "assign_flows_type": config.assign_flows_type,
            "seed": config.seed,
            "path_finder": asdict(self._path_finder_params),
            "demand": {
                f"origin_{origin}": dict(vars(demand))
                for origin, demand in (config.demand_params or {}).items()
            },
        }

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _assign_demand(self) -> None:
        """Generate the demand of every origin node.

        Origins are processed in node discovery order (Network.loading_order). Built-in
        patterns do not depend on it, but custom patterns that draw from NumPy's global
        generator do: a fixed order keeps seeded runs reproducible.
        """
        origins = set(self.origin_nodes)
        for node_id in self.network.loading_order:
            if node_id not in origins:
                continue
            demand = self.demand_generator.generate(node_id)
            self.network.set_demand(node_id, demand)
            logger.info("Total demand of origin node %s: %s", node_id, demand.sum())

    def _controllers(self) -> tuple[set, list]:
        """Controller nodes and links, as the path finder expects them.

        The nodes are the controller nodes (``controller_gaters``) plus both ends of every
        controller link (separator), since detours are added at all of them.
        """
        links = [link_id for link_id, link in self.network.links.items() if link.is_controller]
        nodes = {node.id for node in self.network.nodes.values() if node.is_controller}
        for start, end in links:
            nodes.update((start, end))
        return nodes, links

    def _init_route_choice(self) -> None:
        """OD flows and path finder (only with destination nodes)."""
        self.od_manager = ODManager(self.simulation_steps)
        self.od_manager.init_od_flows(
            self.origin_nodes, self.destination_nodes, self.config.od_flows or None
        )

        controller_nodes, controller_links = self._controllers()
        # The path finder reads link state at step 0, so the network must be allocated.
        self.path_finder = PathFinder(
            self.network.links,
            params=self._path_finder_params,
            controller_nodes=controller_nodes,
            controller_links=controller_links,
            od_manager=self.od_manager,
        )
        self.path_finder.find_od_paths(
            od_pairs=self.od_manager.od_flows.keys(), nodes=self.network.nodes
        )
        paths = self.path_finder.od_paths
        logger.info("Routes: %d paths for %d OD pairs", sum(map(len, paths.values())), len(paths))

    # ------------------------------------------------------------------
    # Time loop
    # ------------------------------------------------------------------

    def step(self) -> int:
        """Simulate the next time step and return it."""
        if self.time_step >= self.simulation_steps:
            raise RuntimeError(
                f"Simulation finished: all {self.simulation_steps} steps have been run."
            )
        self.time_step += 1
        self.network.network_loading(
            self.time_step,
            route_choice=self.path_finder,
            assign_flows_type=self.config.assign_flows_type,
        )
        for observer in self._observers:
            observer(self, self.time_step)
        return self.time_step

    def add_observer(self, observer: Callable) -> None:
        """Call ``observer(simulation, time_step)`` after every simulated step.

        Observers read the state (e.g. ``pednstream.viz.LiveViewer`` sends it to a viewer
        process); they must not change it. Without observers a step costs nothing extra.
        """
        if not callable(observer):
            raise TypeError(f"observer must be callable, got {type(observer).__name__}")
        self._observers.append(observer)

    def remove_observer(self, observer: Callable) -> None:
        """Stop calling an observer added with ``add_observer``."""
        self._observers.remove(observer)

    def run(self, until: Optional[int] = None) -> None:
        """Simulate up to time step ``until`` (default: simulation_steps).

        Args:
            until (int | None): last time step to simulate.
        """
        until = self.simulation_steps if until is None else until
        if not self.time_step <= until <= self.simulation_steps:
            raise ValueError(
                f"until must be between {self.time_step} and {self.simulation_steps}, got {until}."
            )
        if self.time_step == until:
            return None
        start, first = time.perf_counter(), self.time_step + 1
        logger.info("Simulating steps %d to %d", first, until)
        while self.time_step < until:
            self.step()
        logger.info("Simulated steps %d to %d in %.1f s", first, until, time.perf_counter() - start)
        return None
