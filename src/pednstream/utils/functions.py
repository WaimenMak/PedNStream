import numpy as np


# TODO: not used by PedNStream; to be reviewed by an expert (keep or remove).
class UniSpeedDensityFd:
    """A callable class to model travel speed based on traffic density.
    
    This encapsulates the fundamental diagram parameters.
    """

    def __init__(self, v_f, k_critical, k_jam, model_type="yperman", noise_std=0):
        """Initializes the travel speed model with hyperparameters.
        
        Args:
        v_f: Free-flow speed.
        k_critical: Critical density.
        k_jam: Jam density.
        model_type: The type of fundamental diagram model to use.   
        noise_std: Standard deviation of noise to add to the speed.
        """
        if k_jam <= k_critical:
            raise ValueError("k_jam must be greater than k_critical")
        self.v_f = v_f
        self.k_critical = k_critical
        self.k_jam = k_jam
        self.u0 = 1.5
        self.gamma = self.u0 * self.k_critical
        self.model_type = model_type
        self.noise_std = noise_std

    def __call__(self, density: float) -> float:
        """Calculate the travel speed for a given density."""
        # type1: linear density speed fundamental diagram (Greenshields)
        if self.model_type == "greenshields":
            if density <= self.k_critical:
                v = self.v_f
            elif self.k_critical < density:
                v = max(
                    0,
                    -self.v_f * (density - self.k_jam) / (self.k_jam - self.k_critical),
                )

        # type2: triangular density flow fundamental diagram (Yperman's LTM)
        elif self.model_type == "yperman":
            if density <= self.k_critical:
                v = self.v_f
            elif self.k_critical < density:
                v = max(
                    0,
                    (self.k_critical * self.v_f)
                    / (self.k_jam - self.k_critical)
                    * (self.k_jam / density - 1),
                )

        # type3: Smulders’ fundamental diagram vehiclar
        elif self.model_type == "smulders":
            if density <= self.k_critical:
                v = self.u0 * (1 - density / self.k_jam)
            elif self.k_critical < density:
                v = max(0, self.gamma * (1 / density - 1 / self.k_jam))

        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        if self.noise_std > 0:
            v += np.random.normal(0, self.noise_std)

        return max(0, v)


# TODO: not used by PedNStream; to be reviewed by an expert (keep or remove).
def travel_cost(link, inflow, outflow):
    """Calculate the travel time of a link."""
    return link.length / (
        link.free_flow_speed * (1 - (inflow + outflow) / link.capacity)
    )


# TODO: not used by PedNStream; to be reviewed by an expert (keep or remove).
def cal_travel_speed(density, v_f, k_critical, k_jam):
    """Calculate the travel speed of a link based on density."""
    if density <= k_critical:
        return v_f
    return max(0, -v_f * (density - k_jam) / (k_jam - k_critical))


# TODO: not used by PedNStream; to be reviewed by an expert (keep or remove).
def cal_free_flow_speed(density_i, density_j, v_f):
    """Calculate the travel speed based on densities."""
    if density_i + density_j == 0:
        return v_f

    rho = density_i / (density_i + density_j)
    v_f = v_f / np.exp(1 - rho)
    return v_f


# TODO: not used by PedNStream; to be reviewed by an expert (keep or remove).
def cal_travel_time(link_length, density, v_max, k_critical, k_jam):
    """Calculate the travel time of a link"""
    speed = cal_travel_speed(density, v_max, k_critical, k_jam)
    if speed == 0:
        return float("inf")
    return link_length / speed


# TODO: not used by PedNStream; to be reviewed by an expert (keep or remove).
def cal_link_flow_fd(density, v_f, k_jam, k_critical, shock_wave):
    """Triangular fundamental diagram, return link flow."""
    if density <= k_critical:
        return v_f * density
    else:
        return shock_wave * (k_jam - density)


def cal_link_flow_kv(density, v):
    """Link flow q = v * density."""
    return v * density


class BiDirectionalFd:
    def __init__(
        self, v_f, k_critical, k_jam, model_type="yperman", bi_factor=1.5, noise_std=0
    ):
        self.v_f, self.k_critical, self.k_jam, self.bi_factor = (
            v_f,
            k_critical,
            k_jam,
            bi_factor,
        )
        self.model_type = model_type
        self.u0 = v_f  # max speed
        self.gamma = self.u0 * self.k_critical

        self.noise_std = noise_std

    def __call__(self, k_self, k_opp):
        # TODO: fix unbound v
        k_eff = k_self + self.bi_factor * k_opp
        if self.model_type == "greenshields":
            if k_eff <= self.k_critical:
                v = self.v_f
            elif self.k_critical < k_eff:
                v = max(
                    0, -self.v_f * (k_eff - self.k_jam) / (self.k_jam - self.k_critical)
                )
        elif self.model_type == "yperman":
            if k_eff <= self.k_critical:
                v = self.v_f
            elif self.k_critical < k_eff:
                v = max(
                    0,
                    (self.k_critical * self.v_f)
                    / (self.k_jam - self.k_critical)
                    * (self.k_jam / k_eff - 1),
                )
        elif self.model_type == "smulders":
            if k_eff <= self.k_critical:
                v = self.v_f * (1 - k_eff / self.k_jam)
            elif self.k_critical < k_eff:
                v = max(0, self.gamma * (1 / k_eff - 1 / self.k_jam))
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        if self.noise_std > 0:
            v += np.random.normal(0, self.noise_std)
        return max(0, v)
