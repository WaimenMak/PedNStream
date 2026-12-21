"""Demand at the origin nodes and OD flows for route choice.

``DemandGenerator`` draws the demand profile of every origin (pedestrians entering per time
step) from a named pattern. ``ODManager`` holds the relative flows between origin and
destination pairs, which the path finder turns into turning fractions.

Randomness: every origin draws from its own generator, ``np.random.default_rng([seed,
origin_id])``. With a seed the demand is reproducible, origins are independent of each other
and of the order they are generated in, and NumPy's global generator (used by the rest of the
simulation) is not touched. Without a seed every run differs.
"""

import logging
from dataclasses import dataclass, fields
from typing import Any, Callable, Dict, Mapping, Optional

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_PATTERN = "gaussian_peaks"


@dataclass(frozen=True)
class DemandConfig:
    """Demand settings of one origin: the ``demand.origin_<id>`` section of the YAML file.

    The defaults apply to settings an origin does not give, and to origins without a section.
    """

    peak_lambda: float = 10.0
    base_lambda: float = 5.0
    pattern: str = DEFAULT_PATTERN
    peak_position: float = 0.5  # single_peak: position of the peak (0.0-1.0 of the run)

    @classmethod
    def from_params(cls, params: Any) -> "DemandConfig":
        """Build from a ``DemandParams`` object or a dict; other keys are ignored.

        Args:
            params: the origin's demand settings.

        Returns:
            DemandConfig: the settings, with defaults for the missing ones.
        """
        values = params if isinstance(params, Mapping) else vars(params)
        names = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in names})


class ODManager:
    """Manages Origin-Destination flows and operations."""

    def __init__(self, simulation_steps: int) -> None:
        """Initialize ODManager with simulation steps."""
        self.od_flows = {}  # {(o,d): array of flows}
        self.simulation_steps = simulation_steps
        self._default_zero_flow = np.zeros(self.simulation_steps + 1)

    def init_od_flows(
        self, origin_nodes: list, destination_nodes: list, od_flows: dict = None
    ) -> None:
        """Initialize OD flows with user-defined values.

        Args:
            origin_nodes: List of origin node IDs
            destination_nodes: List of destination node IDs
            od_flows: Dictionary {(o,d): array or float} of flows
                     If float provided, will be expanded to constant array
        """
        if od_flows:
            self._set_predefined_flows(od_flows)
        else:
            # Initialize with ones, the ratio are all equal
            logger.debug("No OD flows provided: every OD pair gets the same share")
            for o in origin_nodes:
                for d in destination_nodes:
                    if o != d:
                        self.od_flows[(o, d)] = np.ones(self.simulation_steps + 1) # Necessary at network initialization, one per simulation

    def _set_predefined_flows(self, od_flows: dict) -> None: # Set predefined OD flows from YAML file
        """Set predefined OD flows.
        
        Args:
            od_flows: Dictionary {(o,d): array or float} of flows
        """
        for (o, d), flow in od_flows.items():
            if isinstance(
                flow, (int, float)
            ):  # if the element in od_flows is a single value
                self.od_flows[(o, d)] = np.full(self.simulation_steps + 1, flow)
            else:
                if (
                    len(flow) != self.simulation_steps + 1
                ):  # if the element in od_flows is a list or array
                    raise ValueError(
                        f"Flow array length for OD pair ({o},{d}) must match simulation_steps"
                    )
                self.od_flows[(o, d)] = np.array(flow)

    def get_od_flow(self, origin: int, destination: int, time_step: int) -> float:
        """Get flow for specific OD pair at time step.
        
        Args:
            origin: Origin node ID
            destination: Destination node ID
            time_step: Time step index

        Returns:
            Flow value for the specified OD pair at the given time step
        """
        return self.od_flows.get((origin, destination), self._default_zero_flow)[
            time_step
        ]


# ----------------------------------------------------------------------------------------
# Built-in patterns: f(simulation_steps, config, rng) -> demand of length simulation_steps + 1
# ----------------------------------------------------------------------------------------


def _time(simulation_steps: int) -> np.ndarray:
    return np.arange(simulation_steps + 1)


def _bump(time: np.ndarray, center: float, width: float, height: float) -> np.ndarray:
    """Gaussian peak of the given height, centered at ``center`` with standard deviation ``width``."""
    return height * np.exp(-((time - center) ** 2) / (2 * width**2))


def _sample(lam: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Number of arrivals per step: Poisson draws around the expected demand ``lam``."""
    return rng.poisson(lam=lam)


def gaussian_peaks(simulation_steps: int, config: DemandConfig, rng: np.random.Generator) -> np.ndarray:
    """Two peaks of ``peak_lambda`` above ``base_lambda``, at 1/4 and 3/4 of the run.

    Args:
        simulation_steps: number of steps of the run.
        config: the origin's demand settings.
        rng: the origin's random generator.

    Returns:
        np.ndarray: demand per step.
    """
    t = simulation_steps
    time = _time(t)
    lam = config.base_lambda + _bump(time, t / 4, t / 20, config.peak_lambda) + _bump(
        time, 3 * t / 4, t / 20, config.peak_lambda
    )
    return _sample(lam, rng)


def constant(simulation_steps: int, config: DemandConfig, rng: np.random.Generator) -> np.ndarray:
    """Exactly ``base_lambda`` pedestrians every step (no random draws).

    Args:
        simulation_steps: number of steps of the run.
        config: the origin's demand settings.
        rng: not used.

    Returns:
        np.ndarray: demand per step.
    """
    return np.full(simulation_steps + 1, config.base_lambda, dtype=float)


def sudden_demand(simulation_steps: int, config: DemandConfig, rng: np.random.Generator) -> np.ndarray:
    """``gaussian_peaks`` plus a burst: 20-49 extra pedestrians per step for 10-19 steps.

    The burst starts at a random step.

    Args:
        simulation_steps: number of steps of the run.
        config: the origin's demand settings.
        rng: the origin's random generator.

    Returns:
        np.ndarray: demand per step.
    """
    demand = gaussian_peaks(simulation_steps, config, rng)
    duration = rng.integers(10, 20)
    start = rng.integers(0, max(1, simulation_steps - duration))
    demand[start : start + duration] += rng.integers(20, 50)
    return demand


def multi_peaks(simulation_steps: int, config: DemandConfig, rng: np.random.Generator) -> np.ndarray:
    """1 to 6 peaks, evenly spaced between 15% and 85% of the run.

    Each peak is ``peak_lambda`` times a random factor between 0.5 and 1.5, with a random
    width between 1/30 and 1/10 of the run.

    Args:
        simulation_steps: number of steps of the run.
        config: the origin's demand settings.
        rng: the origin's random generator.

    Returns:
        np.ndarray: demand per step.

    Example:
        Configuration in YAML::

            demand:
              origin_0:
                pattern: multi_peaks
                base_lambda: 5.0
                peak_lambda: 15.0
    """
    t = simulation_steps
    time = _time(t)
    num_peaks = rng.integers(1, 7)
    positions = np.linspace(t * 0.15, t * 0.85, num_peaks)
    heights = config.peak_lambda * rng.uniform(0.5, 1.5, num_peaks)
    widths = rng.uniform(t / 30, t / 10, num_peaks)
    lam = np.full(len(time), config.base_lambda, dtype=float)
    for position, width, height in zip(positions, widths, heights):
        lam += _bump(time, position, width, height)
    return _sample(lam, rng)


def single_peak(simulation_steps: int, config: DemandConfig, rng: np.random.Generator) -> np.ndarray:
    """One peak at ``peak_position`` (0.0-1.0 of the run), 1/10 of the run wide.

    Different positions per origin give staggered demand.

    Args:
        simulation_steps: number of steps of the run.
        config: the origin's demand settings.
        rng: the origin's random generator.

    Returns:
        np.ndarray: demand per step.

    Example:
        Configuration in YAML::

            demand:
              origin_0:
                pattern: single_peak
                base_lambda: 5.0
                peak_lambda: 15.0
                peak_position: 0.3  # peak at 30% of the run
    """
    t = simulation_steps
    lam = config.base_lambda + _bump(_time(t), t * config.peak_position, t / 10, config.peak_lambda)
    return _sample(lam, rng)


BUILT_IN_PATTERNS: Dict[str, Callable[[int, DemandConfig, np.random.Generator], np.ndarray]] = {
    "gaussian_peaks": gaussian_peaks,
    "constant": constant,
    "sudden_demand": sudden_demand,
    "multi_peaks": multi_peaks,
    "single_peak": single_peak,
}


class DemandGenerator:
    """Demand profiles of the origin nodes, one generator per simulation."""

    def __init__(
        self,
        simulation_steps: int,
        demand_params: Optional[Mapping[int, Any]] = None,
        seed: Optional[int] = None,
        params: Optional[dict] = None,
    ) -> None:
        """Initialize the generator.

        Args:
            simulation_steps: number of steps of the run.
            demand_params: demand settings per origin id (``SimulationConfig.demand_params``:
                ``DemandParams`` objects or dicts).
            seed: makes the demand reproducible; None: it differs in every run.
            params: passed unchanged to custom patterns as their ``params`` argument.
        """
        self.simulation_steps = simulation_steps
        self.demand_params = dict(demand_params or {})
        self.seed = seed
        self.params = params if params is not None else {}
        self._custom_patterns: Dict[str, Callable] = {}

    @property
    def pattern_names(self) -> list:
        """Names of the patterns available, built-in and registered."""
        return sorted(set(BUILT_IN_PATTERNS) | set(self._custom_patterns))

    def register_pattern(self, pattern_name: str, pattern_func: Callable) -> None:
        """Register a custom demand pattern; it replaces a built-in one of the same name.

        Args:
            pattern_name: name used in ``demand.origin_<id>.pattern``.
            pattern_func: ``f(origin_id, params) -> np.ndarray`` of length simulation_steps
                or simulation_steps + 1. ``params`` is the dict given to this generator.
        """
        if not callable(pattern_func):
            raise ValueError("pattern_func must be callable")
        self._custom_patterns[pattern_name] = pattern_func

    def config(self, origin_id: int) -> DemandConfig:
        """Demand settings of an origin, with the defaults for anything not given.

        Args:
            origin_id: ID of the origin node.

        Returns:
            DemandConfig: the origin's settings.
        """
        if origin_id not in self.demand_params:
            logger.warning("No demand configuration for origin %s: using the defaults", origin_id)
            return DemandConfig()
        return DemandConfig.from_params(self.demand_params[origin_id])

    def rng(self, origin_id: int) -> np.random.Generator:
        """Random generator of an origin: reproducible with a seed, independent per origin.

        Args:
            origin_id: ID of the origin node.

        Returns:
            np.random.Generator: a new generator, always the same stream for a given seed.
        """
        return np.random.default_rng(None if self.seed is None else [self.seed, origin_id])

    def generate(self, origin_id: int) -> np.ndarray:
        """Demand of an origin, with the pattern given in its settings.

        Args:
            origin_id: ID of the origin node.

        Returns:
            np.ndarray: demand per step.
        """
        config = self.config(origin_id)
        return self.generate_custom(origin_id, config.pattern, config)

    def generate_custom(
        self, origin_id: int, pattern: str, config: Optional[DemandConfig] = None
    ) -> np.ndarray:
        """Demand of an origin with a given pattern.

        Args:
            origin_id: ID of the origin node.
            pattern: name of a built-in or registered pattern.
            config: the origin's settings; looked up when not given.

        Returns:
            np.ndarray: demand per step.

        Raises:
            ValueError: if the pattern is not built in or registered.
        """
        if pattern in self._custom_patterns:
            return self._custom_patterns[pattern](origin_id, params=self.params)
        if pattern not in BUILT_IN_PATTERNS:
            raise ValueError(
                f"Unknown demand pattern: {pattern}. Available patterns: {self.pattern_names}"
            )
        config = self.config(origin_id) if config is None else config
        return BUILT_IN_PATTERNS[pattern](self.simulation_steps, config, self.rng(origin_id))
