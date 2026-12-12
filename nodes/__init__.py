"""Domain-co-located 6-node DAG architecture for OCC AI Video Editor.

Each subpackage owns ONE DAG domain end-to-end (execution runner + tool tiers + dedicated QC agent),
mirroring `gs://occ-brain-preferences/nodes/{node_id}/` 1-to-1:
  1. `nodes.sync_audio`
  2. `nodes.base_take`
  3. `nodes.set_matte`
  4. `nodes.color_grade`
  5. `nodes.captions`
  6. `nodes.final_composite`
"""

from nodes.base import NodeQCEval, NodeToolRegistry, RegisteredTool, run_operational_node_with_qc

__all__ = [
    "NodeQCEval",
    "NodeToolRegistry",
    "RegisteredTool",
    "run_operational_node_with_qc",
]
