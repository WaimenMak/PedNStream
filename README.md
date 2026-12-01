![Coverage Badge](badges/coverage.svg)
# PedNStream: Pedestrian Network Flow Simulator

PedNStream is a light-weight/Python-native pedestrian traffic simulation tool based on the Link Transmission Model (LTM). It enables modeling and simulation of pedestrian movements through complex networks, providing insights into crowd dynamics and flow behaviors.

## Key Features

- **Network-based Simulation**: Model pedestrian movement through interconnected pathways and decision points
- **Flexible Network Configuration**: Support for various network topologies from simple corridors to complex urban layouts
<!-- - **Dynamic Flow Modeling**: Incorporates traffic dynamics including densities, speeds, and queue formation -->
- **Customizable Parameters**: Configure link properties, flow speeds, and capacity constraints
- **Visualization Tools**: Analyze simulation outputs through interactive visualizations and animations

## Modular Design

### Network Module (`src/LTM/network.py`)
The central component managing the simulation network and execution:
- Flow assignment based in link's sending and receiving flow
- Step-by-step simulation execution
- Integration of links and nodes

### Link Module (`src/LTM/link.py`)
Models physical pathways with properties like:
- Length and width
- Free-flow speed
- Critical and jam densities
- Bi-directional flow support

### Node Module (`src/LTM/node.py`)
Handles intersection points and decision making:
- Flow distribution between connected links
- Turning fraction calculation

### Path Finding (`src/LTM/path_finder.py`)
Manages route choice and navigation:
- K shortest paths between origins and destinations
- Route choise based in utility function

## Quick Start

### Basic Network Simulation

A scenario is a folder with a `sim_params.yaml` (see below) and, optionally,
`adj_matrix.npy`, `edge_distances.pkl` (link lengths) and `node_positions.json` (for plots).
Everything you need comes from a single import:

```python
import pednstream as ps

# Load the scenario and build the simulation (network, demand, OD flows and routes)
simulation = ps.Simulation.from_configs(ps.load_config("data/delft/sim_params.yaml"))

# Run every time step (or simulation.step() for one step at a time)
simulation.run()

# Save the results and plot them
ps.OutputHandler(base_dir="outputs", simulation_dir="delft").save_network_state(simulation)
ps.NetworkVisualizer(simulation=simulation).plot_od_paths()
```

A complete, commented walk-through is in [`examples/delft_simulation.py`](examples/delft_simulation.py).

### Configuration Example

```yaml
# sim_params.yaml
network:
  adjacency_matrix: [
    [0, 1, 1, 0, 0, 0],  # node 0
    [1, 0, 0, 1, 0, 0],  # node 1
    [1, 0, 0, 1, 1, 0],  # node 2
    [0, 1, 1, 0, 0, 1],  # node 3
    [0, 0, 1, 0, 0, 1],  # node 4
    [0, 0, 0, 1, 1, 0]   # node 5
  ]
  origin_nodes: [1]
  destination_nodes: [5]
simulation:
  unit_time: 10
  simulation_steps: 500
  default_link:
    length: 50
    width: 1
    free_flow_speed: 1.5
    k_critical: 2
    k_jam: 6
demand:
  origin_0:
    peak_lambda: 15
    base_lambda: 5
```

## Example Scenarios

The `examples/` directory contains various simulation scenarios:
- `long_corridor.py`: Simple bi-directional flow in a corridor
- `nine_node.py`: Grid network with multiple OD pairs
- `delft_exp.py`: Real-world network simulation (Delft, Netherlands)
- `melbourne.py`: Large-scale urban network simulation

## Visualization

PedNStream provides rich visualization capabilities:
- Network state visualization
- Density and flow animations
- Interactive network dashboard
- Time-series analysis tools

![Network Animation Example](./docs/_static/network_animation.gif)
## Demo on Delft Center
[Delft Center Simulation](./docs/_static/delft.mp4)

## Project Structure

```
project_root/
├── src/
│   ├── LTM/              # Core simulation components
│   │   ├── link.py       # Link dynamics
│   │   ├── node.py       # Node behavior
│   │   ├── network.py    # Network management
│   │   └── path_finder.py # Route choice
│   └── utils/            # Utility functions
│       ├── visualizer.py # Visualization tools
│       └── env_loader.py # Environment setup
├── examples/             # Example scenarios
└── data/                 # Network configurations
```

## Contributing

Contributions are welcome! Please check the issues page for current development priorities.

## License

PedNStream is released under the MIT License. See the [LICENSE](./LICENSE) file for details.