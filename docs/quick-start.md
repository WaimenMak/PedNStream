# Quick Start

## Install PedNStream

PedNStream needs Python 3.11 or newer. We recommend installing it in a virtual environment:

```bash
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
```

### From PyPI

```bash
pip install pednstream
```

For the interactive web map, install the `map` extra as well:

```bash
pip install "pednstream[map]"
```

### From source

To get the latest version, or the example scenarios in the `data/` folder of the repository:

```bash
git clone https://github.com/WaimenMak/PedNStream.git
cd PedNStream
pip install .
```

Use `pip install ".[map]"` for the web map, and `pip install -e ".[dev]"` if you want to
change the code (see the contributing guide).

## Import the package

Everything you need comes from a single import:

```python
import pednstream as ps

print(ps.__version__)
```

`ps` gives you `ps.load_config` to read a scenario, `ps.Simulation` to run it, and
`ps.viz` to plot the results.

## Next steps

- [Simulations](user/simulation.md): run your first simulation, change its parameters,
  control it step by step, and read its results. The examples use the Delft scenario in
  the `data/delft/` folder of the repository.
- [Visualization](user/visualization.md): maps, animations, a live view and a web map of the
  results.
- [Logging](user/logging.md): see what PedNStream does during a run.
