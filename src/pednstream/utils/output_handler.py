from __future__ import annotations

import inspect
import json
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from pednstream.ltm.link import Separator

if TYPE_CHECKING:  # imported for type hints only, avoids an import cycle with pednstream.ltm
    from pednstream.ltm.simulation import Simulation


class OutputHandler:
    """Handler for saving simulation outputs to files."""

    def __init__(self, base_dir=None, simulation_dir=None) -> None:
        """Initializes the OutputHandler with a base directory and simulation subdirectory.

        Args:
        base_dir (str or Path, optional): Base directory for outputs. If None, defaults to 'outputs' folder at the same level as the calling file.

        simulation_dir (str or Path, optional): Subdirectory name for this simulation. If None, a timestamped directory will be created.
        """
        if base_dir is None:
            # Get the caller's file location and create outputs folder there
            caller_frame = inspect.stack()[1]
            caller_file = Path(caller_frame.filename).resolve()
            caller_dir = caller_frame.filename if caller_file.is_dir() else caller_file.parent
            self.base_dir = Path(caller_dir) / "outputs"
        else:
            self.base_dir = Path(base_dir)
        
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if simulation_dir is not None:
            self.simulation_dir = self.base_dir / simulation_dir
        else:
            self.simulation_dir = self.base_dir / f"sim_{self.timestamp}"
        
        # Create output directories if they don't exist
        self.simulation_dir.mkdir(parents=True, exist_ok=True)
        
    def save_network_state(self, simulation: Simulation) -> None:
        """Saves complete network state including link and node data.

        Args:
        simulation: Simulation object (its network holds the state, the run holds the parameters)
        """
        network = simulation.network
        controller_gaters = set(simulation.controller_gaters)
        # Save link data
        link_data = {}
        for (u, v), link in network.links.items():
            link_entry = {
                'density': link.density.tolist(),
                'link_flow': link.link_flow.tolist(),
                'speed': link.speed.tolist(),
                'travel_time': link.travel_time.tolist(),
                'inflow': link.inflow.tolist(),
                'outflow': link.outflow.tolist(),
                'num_pedestrians': link.num_pedestrians.tolist(),
                'cumulative_inflow': link.cumulative_inflow.tolist(),
                'cumulative_outflow': link.cumulative_outflow.tolist(),
                'sending_flow': link.sending_flow.tolist(),
                'receiving_flow': link.receiving_flow.tolist(),
                'parameters': {
                    'length': link.length,
                    'width': link.width,
                    'free_flow_speed': link.free_flow_speed,
                    'k_critical': link.k_critical,
                    'k_jam': link.k_jam
                }
            }
            
            # Save gate_width data for outgoing links from gater nodes (for visualization)
            if u in controller_gaters:
                link_entry['back_gate_width'] = link.back_gate_width_data.tolist()
                link_entry['front_gate_width'] = link.front_gate_width_data.tolist()
            
            # Save front_gate_width for incoming links to gater nodes (for visualization)
            # This captures the front gate of link (v->u) where u is a gater node
            if v in controller_gaters:
                if 'front_gate_width' not in link_entry:
                    link_entry['front_gate_width'] = link.front_gate_width_data.tolist()
                if 'back_gate_width' not in link_entry:
                    link_entry['back_gate_width'] = link.back_gate_width_data.tolist()

            # If the link is a separator, save its width data for visualization
            if isinstance(link, Separator) and hasattr(link, 'separator_width_data'):
                link_entry['is_separator'] = True
                link_entry['separator_width'] = link.separator_width_data.tolist()
            
            link_data[f"{u}-{v}"] = link_entry
        
        # Save node data
        node_data = {}
        for node_id, node in network.nodes.items():
            node_data[node.id] = {
                'demand': node.demand.tolist() if node.demand is not None else [],
                'incoming_links': [link.link_id for link in node.incoming_links],
                'outgoing_links': [link.link_id for link in node.outgoing_links]
            }
            # save the total demand of origin and total outflow of destination
            if node_id in simulation.origin_nodes:
                node_data[node_id]['total_demand'] = network.nodes[node_id].virtual_incoming_link.cumulative_outflow[-1]
            if node_id in simulation.destination_nodes:
                node_data[node_id]['total_outflow'] = network.nodes[node_id].virtual_outgoing_link.cumulative_inflow[-1]
        
        # Save network parameters
        network_params = {
            'simulation_steps': simulation.simulation_steps,
            'unit_time': simulation.unit_time,
            'destination_nodes': simulation.destination_nodes,
            'origin_nodes': simulation.origin_nodes,
            # Add other relevant network parameters
            # save the od paths
            'od_paths': (
                {f"{k[0]}-{k[1]}": v for k, v in simulation.path_finder.od_paths.items()}
                if simulation.path_finder is not None else {}
            )
        }
        
        # Save to files
        self._save_json(link_data, 'link_data.json')
        self._save_json(node_data, 'node_data.json')
        self._save_json(network_params, 'network_params.json')
        
    def save_time_series(self, simulation: Simulation) -> None:
        """Saves time series data in CSV format for easy analysis.

        Args:
        simulation: Simulation object
        """
        network = simulation.network
        # Prepare link time series data
        link_series = []
        for (u, v), link in network.links.items():
            for t in range(simulation.simulation_steps):
                link_series.append({
                    'time_step': t,
                    'link_id': f"{u}-{v}",
                    'density': link.density[t],
                    'speed': link.speed[t],
                    'inflow': link.inflow[t],
                    'outflow': link.outflow[t],
                    'num_pedestrians': link.num_pedestrians[t],
                    'cumulative_inflow': link.cumulative_inflow[t],
                    'cumulative_outflow': link.cumulative_outflow[t]
                })
        
        # Save to CSV
        df = pd.DataFrame(link_series)
        df.to_csv(self.simulation_dir / 'time_series.csv', index=False)
    
    def _save_json(self, data, filename) -> None:
        """Helper method to save JSON data.
        
        Args:
        data: Data to be saved (dict)
        filename: Name of the JSON file
        """
        filepath = self.simulation_dir / filename
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    @staticmethod
    def load_simulation(simulation_dir: str) -> dict:
        """Load saved simulation data.
        
        Args:
        simulation_dir (str): Directory containing simulation data

        Returns:
        dict: Dictionary containing simulation data
        """
        data = {}
        simulation_path = Path(simulation_dir)
        
        # Load JSON files
        for filename in ['link_data.json', 'node_data.json', 'network_params.json']:
            filepath = simulation_path / filename
            if filepath.exists():
                with open(filepath, 'r') as f:
                    data[filename.replace('.json', '')] = json.load(f)
        
        # Load time series data if it exists
        csv_path = simulation_path / 'time_series.csv'
        if csv_path.exists():
            data['time_series'] = pd.read_csv(csv_path)
            
        return data