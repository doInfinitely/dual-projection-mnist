"""MCTS tree node model and tree operations."""
from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MCTSNode:
    """Single node in the MCTS tree."""

    node_id: str
    prompt_text: str
    prompt_hash: str
    parent_id: Optional[str]
    children: List[str] = field(default_factory=list)
    N: int = 0          # visit count
    W: float = 0.0      # total reward
    VL: int = 0          # virtual loss count
    locked_by: Optional[str] = None   # worker id or None
    locked_at: Optional[float] = None # timestamp or None
    created_at: float = field(default_factory=time.time)
    created_by_operator: str = ""
    depth: int = 0

    @property
    def Q(self) -> float:
        """Mean reward (W/N), 0 when unvisited."""
        return self.W / self.N if self.N > 0 else 0.0


def _hash_prompt(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class MCTSTree:
    """In-memory MCTS tree backed by a node dict."""

    def __init__(self) -> None:
        self.nodes: Dict[str, MCTSNode] = {}
        self.root_id: Optional[str] = None

    # -- mutators ----------------------------------------------------------

    def add_node(
        self,
        prompt_text: str,
        parent_id: Optional[str] = None,
        operator: str = "",
        node_id: Optional[str] = None,
    ) -> MCTSNode:
        nid = node_id or str(uuid.uuid4())
        depth = 0
        if parent_id is not None:
            parent = self.nodes[parent_id]
            depth = parent.depth + 1

        node = MCTSNode(
            node_id=nid,
            prompt_text=prompt_text,
            prompt_hash=_hash_prompt(prompt_text),
            parent_id=parent_id,
            depth=depth,
            created_by_operator=operator,
        )
        self.nodes[nid] = node

        if parent_id is not None:
            self.nodes[parent_id].children.append(nid)

        if self.root_id is None:
            self.root_id = nid

        return node

    # -- queries -----------------------------------------------------------

    def get_node(self, node_id: str) -> MCTSNode:
        return self.nodes[node_id]

    def get_children(self, node_id: str) -> List[MCTSNode]:
        return [self.nodes[cid] for cid in self.nodes[node_id].children]

    def path_to_root(self, node_id: str) -> List[str]:
        """Return list of node ids from *node_id* up to root (inclusive)."""
        path: List[str] = []
        cur: Optional[str] = node_id
        while cur is not None:
            path.append(cur)
            cur = self.nodes[cur].parent_id
        return path

    def get_leaves(self) -> List[MCTSNode]:
        return [n for n in self.nodes.values() if not n.children]

    def node_count(self) -> int:
        return len(self.nodes)

    def load_checkpoint(self, data: Dict[str, Any]) -> None:
        """Restore tree from a checkpoint dict (snapshot or viz snapshot format)."""
        self.nodes.clear()
        self.root_id = data.get("root_id")
        for n in data["nodes"]:
            nid = n.get("node_id") or n.get("id")
            node = MCTSNode(
                node_id=nid,
                prompt_text=n.get("prompt_text", ""),
                prompt_hash=n.get("prompt_hash", _hash_prompt(n.get("prompt_text", ""))),
                parent_id=n.get("parent_id"),
                children=list(n.get("children", [])),
                N=n.get("N", 0),
                W=n.get("W", 0.0),
                VL=0,
                locked_by=None,
                locked_at=None,
                created_by_operator=n.get("operator") or n.get("created_by_operator", ""),
                depth=n.get("depth", 0),
            )
            self.nodes[nid] = node

    # -- serialization -----------------------------------------------------

    def snapshot(self) -> Dict[str, Any]:
        """Return a JSON-serializable snapshot of the full tree."""
        nodes_out: List[Dict[str, Any]] = []
        for n in self.nodes.values():
            nodes_out.append({
                "node_id": n.node_id,
                "prompt_text": n.prompt_text,
                "prompt_hash": n.prompt_hash,
                "parent_id": n.parent_id,
                "children": list(n.children),
                "N": n.N,
                "W": n.W,
                "Q": n.Q,
                "VL": n.VL,
                "locked_by": n.locked_by,
                "locked_at": n.locked_at,
                "created_at": n.created_at,
                "created_by_operator": n.created_by_operator,
                "depth": n.depth,
            })
        return {"root_id": self.root_id, "node_count": self.node_count(), "nodes": nodes_out}
