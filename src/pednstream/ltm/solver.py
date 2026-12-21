"""Node model: how many pedestrians cross a node in one time step.

At each time step, every incoming link of a node offers a sending flow ``s`` (the
pedestrians that could leave it) and every outgoing link offers a receiving flow ``r``
(the pedestrians it could take in). The node model splits the sending flows over the
outgoing links with the node's turning fractions (no U-turns) and limits them by the
receiving flows. The result is the flow vector
``q = [outflow of each incoming link, inflow of each outgoing link]``, of length
``source_num + dest_num``, which Node.update_links writes to the links.

Turning fractions are a flat array of length ``edge_num``: for each incoming link, in
order, the fractions towards every outgoing link except its own reverse link.

The solver depends on the node type (see node.node_type):

- "onetoone": two incoming and two outgoing links, so each incoming link has a single
  onward link and its flow is the minimum of its sending flow and that link's
  receiving flow.
- "regular": any other node, solved with one of two methods:

  - "classic" (the default): each turning movement gets the smaller of its demand
    (turning fraction times sending flow) and its share of the receiving flow of its
    outgoing link, shared in proportion to the demand towards that link.
  - "optimal": a linear program that maximizes the total flow, with a penalty
    (weight ``node.w``) for deviating from the turning fractions. If it fails, the
    node keeps its previous flows.

  Both methods round the flows down to whole pedestrians.
"""

import warnings
from typing import Optional

import numpy as np
from scipy.optimize import linprog

_DEFAULT_METHOD = "classic"  # used when neither method= nor the deprecated type= is given


def _method_from_deprecated_type(
    method: Optional[str], type_: Optional[str], function_name: str
) -> str:
    """Return the solver method, accepting the deprecated ``type`` keyword.

    ``method`` defaults to None rather than "classic" so that an explicit
    ``method="classic"`` can be told apart from the default and rejected together with
    ``type``.

    Args:
        method: The value of the ``method`` argument, or None if not given.
        type_: The value of the deprecated ``type`` argument, or None if not given.
        function_name: Name of the public function, used in the messages.

    Returns:
        ``type_`` if it was given, otherwise ``method``, or "classic" if neither was given.

    Raises:
        TypeError: If both ``method`` and ``type`` are given.
    """
    if type_ is None:
        return _DEFAULT_METHOD if method is None else method
    if method is not None:
        raise TypeError(
            f"{function_name}() got both 'method' and the deprecated 'type'; "
            "pass only method=."
        )
    # stacklevel=3 points the warning at the caller of the public function.
    warnings.warn(
        f"The 'type' argument of {function_name}() is deprecated; use method= instead.",
        DeprecationWarning,
        stacklevel=3,
    )
    return type_


def solve(
    node,
    s: np.ndarray,
    r: np.ndarray,
    method: Optional[str] = None,
    *,
    type: Optional[str] = None,  # deprecated name of method, kept for old callers
) -> Optional[np.ndarray]:
    """Compute the flow vector q for the given node.

    Args:
        node: The Node instance (must have .type and relevant attributes).
        s: Sending flow array of shape (source_num,).
        r: Receiving flow array of shape (dest_num,).
        method: Solver variant for regular nodes, "classic" or "optimal" (ignored for
            "onetoone" nodes). None (the default) means "classic".
        type: Deprecated name of ``method``; passing it emits a DeprecationWarning.

    Returns:
        q: Flow vector of shape (source_num + dest_num,), or None when the "optimal"
        solver fails: the node then keeps its previous flows (see Node.assign_flows).

    Raises:
        TypeError: If both ``method`` and the deprecated ``type`` are given.
        ValueError: If the node type or the method is unknown.
    """
    method = _method_from_deprecated_type(method, type, "solve")
    if node.type == "onetoone":
        return _solve_onetoone(node, s, r)
    elif node.type == "regular":
        return _solve_regular(node, s, r, method=method)
    else:
        raise ValueError(f"Unknown node type: {node.type}")

# ------------------------------------------------------------------
# One-to-one node solver
# ------------------------------------------------------------------
def _solve_onetoone(node, s: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Flows = q = [S0, S1, R0, R1], S1 and R1 are virtual links."""
    flows = np.array(
        [
            np.min([s[0], r[1]]),
            np.min([s[1], r[0]]),
            np.min([s[1], r[0]]),
            np.min([s[0], r[1]]),
        ]
    )
    if np.any(flows < 0):
        # A dedicated exception (e.g. a SimulationError in pednstream/exceptions.py)
        # would be a better choice than Warning, which is meant for warnings.warn.
        raise Warning(f"Negative flows detected: {flows}")
    return flows

# ------------------------------------------------------------------
# Regular node solver
# ------------------------------------------------------------------

def _solve_regular(
    node, s: np.ndarray, r: np.ndarray, method: str = "classic"
) -> Optional[np.ndarray]:
    """Flows of a regular node with the "classic" or "optimal" solver.

    Returns:
        The flow vector q, or None when the "optimal" solver fails (keep the previous
        flows, see Node.assign_flows).
    """
    if method == "optimal":
        return _solve_regular_optimal(node, s, r)
    elif method == "classic":
        return _solve_regular_classic(node, s, r)
    else:
        raise ValueError(f"Invalid method: {method}")

def _solve_regular_optimal(node, s: np.ndarray, r: np.ndarray) -> Optional[np.ndarray]:
    """Flows of a regular node from a linear program.

    It maximizes the total flow, with a penalty (weight node.w) for deviating from the
    turning fractions.

    Returns:
        The flow vector q, or None when the linear program fails: the node then keeps
        its previous flows (see Node.assign_flows).
    """
    A_eq =_build_matrix_A_eq(
        node.turning_fractions, node.edge_num, node.dest_num
    )
    # solve the linear programming problem
    w = node.w * np.ones(2 * node.edge_num)  # variables for the penalty term
    c = -1 * np.ones(node.edge_num)  # variables for the flow
    c = np.concatenate((c, w))
    assert node.edge_num > 0
    b_ub = np.concatenate((s, r))

    if A_eq is not None:
        res = linprog(
            c,
            A_ub=node.A_ub,
            A_eq=A_eq,
            b_ub=b_ub,
            b_eq=np.zeros(node.edge_num),
            method="highs",
        )
    else:
        res = linprog(c, A_ub=node.A_ub, b_ub=b_ub, method="highs")
    if res.success:
        flows = node.A_ub @ np.floor(res.x)
        # Ensure non-negative flows and round down to nearest integer
        return np.maximum(0, flows)
    return None

def _build_matrix_A_eq(
    turning_fractions: Optional[np.ndarray], edge_num: int, dest_num: int
) -> Optional[np.ndarray]:
    """Build the turning fractions matrix A_eq.

    Args:
        turning_fractions: Array of turning fraction values
        edge_num: Number of edges
        dest_num: Number of destination links

    Returns:
        The matrix A_eq, or None without turning fractions (the linear program then has
        no equality constraints).
    """
    if turning_fractions is None:
        return None

    assert len(turning_fractions) == edge_num

    # Initialize A_eq matrix with zeros
    A_eq = np.zeros((edge_num, edge_num + 2 * edge_num))

    for i in range(edge_num):
        source_idx = i // (dest_num - 1)
        start_ind = source_idx * (dest_num - 1)

        # Set turning fractions for all destinations from this source
        A_eq[i, start_ind : start_ind + dest_num - 1] = turning_fractions[i]
        # the penalty term for the edge from the same source-destination pair should be 0
        A_eq[i, i] = turning_fractions[i] - 1  # the lth column is phi - 1
        A_eq[i, edge_num + i * 2 : edge_num + (i + 1) * 2] = np.array([1, -1])  # the penalty term

    return A_eq

def _solve_regular_classic(node, s: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Flows of a regular node with the "classic" method.

    Each turning movement from incoming link i to outgoing link j gets the smaller of
    its demand, p[i, j] * s[i], and its share of the receiving flow r[j]. r[j] is
    shared among the incoming links in proportion to their demand towards j. Unlike a
    FIFO node model, a full outgoing link does not hold back the movements of the same
    incoming link towards other outgoing links.

    Returns:
        The flow vector q, rounded down to whole pedestrians.
    """
    # Adapted from the node update of the original LTM paper.
    s_tiled = np.tile(s, (node.source_num, 1))
    p = node.turning_fractions.reshape(node.dest_num, node.source_num - 1)
    # Add zero diagonal elements to make it a square matrix (m x m)
    p_square = np.zeros((node.dest_num, node.source_num))
    # Fill non-diagonal elements with the reshaped turning fractions
    p_square[node.mask] = p.flatten()
    p = p_square

    # demand[i, j] = p[i, j] * s[i]: pedestrians from incoming link i towards outgoing
    # link j. Sum over the incoming links for the total demand towards each j.
    weighted_s_frac = p * s_tiled.T
    row_sums = np.sum(weighted_s_frac, axis=0, keepdims=True)
    # Share of incoming link i in the demand towards j (1e-5 avoids dividing by zero
    # when nobody heads to j), then the part of r[j] that i gets.
    weighted_s = weighted_s_frac / np.where(row_sums != 0, row_sums, 1e-5)
    weighted_sr = r * weighted_s

    flows_list = []
    for i in range(node.edge_num):
        source_idx = i // (node.dest_num - 1)
        destination_idx = i % (node.dest_num - 1)
        # Each movement is limited on its own: no minimum over the other outgoing links
        # of the same incoming link (that would be the FIFO rule).
        g_ij = min(
            node.turning_fractions[i] * s[source_idx],
            weighted_sr[source_idx][node.mask[source_idx, :]][destination_idx],
        )
        flows_list.append(g_ij)
    flows = node.A_ub[:, : node.edge_num] @ np.floor(np.array(flows_list))
    return np.maximum(0, flows)
