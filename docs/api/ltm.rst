pednstream.ltm
==============

.. automodule:: pednstream.ltm

.. currentmodule:: pednstream.ltm

The building blocks of the Link Transmission Model, for networks built in code and custom
workflows. ``Simulation`` is documented under :doc:`pednstream`.

Network
-------

.. autosummary::
   :toctree: generated
   :nosignatures:

   Network
   NetworkConfig
   RouteChoice

Nodes and links
---------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   Node
   NodeConfig
   Link
   LinkConfig
   Separator
   solve_node_flows

Route choice and demand
-----------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   PathFinder
   PathFinderParams
   ODManager
   DemandGenerator
