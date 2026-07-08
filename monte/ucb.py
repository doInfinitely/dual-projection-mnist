"""UCB selection with virtual loss support."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from .tree import MCTSNode


def q_eff(node: MCTSNode, vl_w: float) -> float:
    """Effective Q value penalised by virtual loss."""
    denom = max(node.N + node.VL, 1e-9)
    return (node.W - vl_w * node.VL) / denom


def ucb_score(
    child: MCTSNode,
    parent: MCTSNode,
    c: float,
    vl_n: float,
    vl_w: float,
) -> float:
    """UCB1 score for *child* under *parent* with virtual-loss adjustments."""
    q = q_eff(child, vl_w)
    n_parent_eff = parent.N + vl_n * parent.VL
    n_child_eff = child.N + vl_n * child.VL
    exploration = c * math.sqrt(math.log(n_parent_eff + 1) / (n_child_eff + 1))
    return q + exploration


def select_child(
    parent: MCTSNode,
    children: List[MCTSNode],
    c: float,
    vl_n: float,
    vl_w: float,
) -> Optional[MCTSNode]:
    """Select the best child by UCB.

    Priority: unlocked & unvisited children first, then highest UCB score.
    Returns ``None`` if *children* is empty.
    """
    if not children:
        return None

    # prefer unlocked, unvisited children (N==0)
    fresh = [ch for ch in children if ch.N == 0 and ch.locked_by is None]
    if fresh:
        # break ties deterministically by node_id
        return min(fresh, key=lambda n: n.node_id)

    best: Optional[MCTSNode] = None
    best_score = -math.inf
    for ch in children:
        s = ucb_score(ch, parent, c, vl_n, vl_w)
        if s > best_score:
            best_score = s
            best = ch
    return best


def ucb_components(
    child: MCTSNode,
    parent: MCTSNode,
    c: float,
    vl_n: float,
    vl_w: float,
) -> Dict[str, Any]:
    """Return a breakdown dict for the probe / dashboard view."""
    q = q_eff(child, vl_w)
    n_parent_eff = parent.N + vl_n * parent.VL
    n_child_eff = child.N + vl_n * child.VL
    exploration = c * math.sqrt(math.log(n_parent_eff + 1) / (n_child_eff + 1))
    vl_penalty = vl_w * child.VL / max(child.N + child.VL, 1e-9)
    return {
        "node_id": child.node_id,
        "Q_eff": q,
        "exploration_term": exploration,
        "vl_penalty": vl_penalty,
        "ucb_total": q + exploration,
        "N": child.N,
        "VL": child.VL,
        "locked_by": child.locked_by,
    }
