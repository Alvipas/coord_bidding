"""
Scenario tree generation for Löhndorf & Wozabal (2022).

Implements Algorithm 1: k-means clustering stage-by-stage to minimise the
nested Wasserstein-2 distance between the original stochastic process and
the discrete scenario tree (§5.1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans

from params import MarketParams, NumericalParams
from price_model import DayAheadModel, IntradayModel, tradeable_hours


@dataclass
class ScenarioNode:
    """A single node in the scenario tree."""

    stage: int
    node_id: int
    parent_id: int | None
    price: np.ndarray        # ξ̃_t: conditional mean prices at this node, shape (H,)
    probability: float
    children: list[int] = field(default_factory=list)


@dataclass
class ScenarioTree:
    """
    Discrete scenario tree for the T-stage stochastic program (§5.1).

    nodes[t] is a list of ScenarioNode objects at stage t.
    """

    T: int
    H: int
    nodes: list[list[ScenarioNode]]   # nodes[t][k] = node k at stage t

    def n_nodes(self, t: int) -> int:
        return len(self.nodes[t])

    def node_prices(self, t: int) -> np.ndarray:
        """Return price matrix of shape (n_nodes_t, H) at stage t."""
        return np.stack([nd.price for nd in self.nodes[t]])

    def node_probs(self, t: int) -> np.ndarray:
        """Return probability vector of shape (n_nodes_t,) at stage t."""
        return np.array([nd.probability for nd in self.nodes[t]])

    def children_of(self, t: int, k: int) -> list[int]:
        return self.nodes[t][k].children

    def path_to_root(self, t: int, k: int) -> list[tuple[int, int]]:
        """Return list of (stage, node_id) from root to node (t, k)."""
        path = [(t, k)]
        node = self.nodes[t][k]
        while node.parent_id is not None:
            t -= 1
            k = node.parent_id
            node = self.nodes[t][k]
            path.append((t, k))
        return list(reversed(path))


def _node_count_schedule(L_T: int, T: int) -> list[int]:
    """
    Compute number of nodes L_t at each stage (eq. 37).

    L_t = floor(t * L_T / T), t = 1, ..., T-1; L_0 = 1; L_T = L_T.
    """
    schedule = [1]
    for t in range(1, T):
        schedule.append(max(1, int(t * L_T / T)))
    schedule.append(L_T)
    return schedule


def build_scenario_tree(
    da_model: DayAheadModel,
    id_model: IntradayModel,
    market: MarketParams,
    num_params: NumericalParams,
    p1_fixed: np.ndarray | None = None,
) -> ScenarioTree:
    """
    Build a scenario tree using Algorithm 1.

    If p1_fixed is given, the tree is conditioned on those DA prices (used
    for out-of-sample evaluation). Otherwise a single DA price draw seeds
    the intraday simulation.

    The algorithm proceeds stage by stage:
    1. For the node with the largest within-partition Wasserstein distance,
       add a new child cluster (split).
    2. Repeat until L_t nodes are created.
    3. Apply martingale correction (Remark 1) to shift conditional means.
    """
    rng = np.random.default_rng(num_params.seed)
    T = market.T
    H = market.H
    N = num_params.n_samples
    L_schedule = _node_count_schedule(num_params.L_T, T)

    # Root node: t = 0 (DA bid stage, prices not yet known)
    root_price = da_model.baseline.copy()
    root = ScenarioNode(
        stage=0, node_id=0, parent_id=None, price=root_price, probability=1.0
    )
    nodes: list[list[ScenarioNode]] = [[root]]

    # Simulate raw intraday paths from the DA price realisation.
    if p1_fixed is None:
        p1 = da_model.sample_prices(1)[0]
    else:
        p1 = p1_fixed

    # Stage 1: single node (DA price realization)
    da_node = ScenarioNode(
        stage=1, node_id=0, parent_id=0, price=p1.copy(), probability=1.0
    )
    root.children.append(0)
    nodes.append([da_node])

    # Simulate N intraday price paths (stages 2..T) from p1
    # id_model.simulate_paths returns shape (N, T+1, H) — index 0 = p1 (t=1)
    all_paths = id_model.simulate_paths(p1, N, T - 1)  # (N, T, H): t=1..T

    # For stages t = 2, …, T build nodes by successive k-means splitting
    # We track which sample indices belong to each leaf node
    leaf_sample_indices: dict[int, np.ndarray] = {0: np.arange(N)}

    for t in range(2, T + 1):
        L_t = L_schedule[t]
        prev_nodes = nodes[t - 1]
        new_nodes: list[ScenarioNode] = []

        # Greedily split until we have L_t nodes at this stage.
        # Initialise: each parent node has one child = its conditional mean.
        # parent_node_id -> list of child node_ids so far at this stage
        parent_to_children: dict[int, list[int]] = {}
        child_sample_map: dict[int, np.ndarray] = {}

        # One initial child per parent (unconditional mean)
        for parent_node in prev_nodes:
            pid = parent_node.node_id
            idx = leaf_sample_indices.get(pid, np.array([], dtype=int))
            if len(idx) == 0:
                continue
            prices_t = all_paths[idx, t - 1, :]   # shape (|idx|, H)
            mean_price = prices_t.mean(axis=0)
            child_id = len(new_nodes)
            child = ScenarioNode(
                stage=t,
                node_id=child_id,
                parent_id=pid,
                price=mean_price,
                probability=parent_node.probability,
            )
            parent_node.children.append(child_id)
            new_nodes.append(child)
            parent_to_children[pid] = [child_id]
            child_sample_map[child_id] = idx

        # Iteratively split the node with highest within-cluster variance
        while len(new_nodes) < L_t:
            # Find node with largest total squared distance to its centroid
            best_node_id = -1
            best_dist = -1.0
            for cid, idx in child_sample_map.items():
                if len(idx) < 2:
                    continue
                prices = all_paths[idx, t - 1, :]
                centroid = new_nodes[cid].price
                dist = float(np.sum((prices - centroid) ** 2))
                if dist > best_dist:
                    best_dist = dist
                    best_node_id = cid

            if best_node_id < 0:
                break   # no further splits possible

            # Split best node into 2 using k-means
            idx = child_sample_map[best_node_id]
            prices = all_paths[idx, t - 1, :]
            km = KMeans(n_clusters=2, n_init=1, random_state=num_params.seed)
            km.fit(prices)
            labels = km.labels_

            parent_id = new_nodes[best_node_id].parent_id
            parent_prob = nodes[t - 1][parent_id].probability if parent_id is not None else 1.0

            # Replace the split node with two new nodes
            for k in range(2):
                k_idx = idx[labels == k]
                if len(k_idx) == 0:
                    continue
                mean_price = prices[labels == k].mean(axis=0)
                # Apply martingale correction (Remark 1):
                # shift so that weighted mean of children = parent price at t-1
                parent_price = nodes[t - 1][parent_id].price
                bias = mean_price - parent_price
                mean_price_corrected = mean_price - bias  # centred at parent

                prob = parent_prob * len(k_idx) / len(idx)
                new_id = len(new_nodes)
                child = ScenarioNode(
                    stage=t,
                    node_id=new_id,
                    parent_id=parent_id,
                    price=mean_price_corrected,
                    probability=prob,
                )
                nodes[t - 1][parent_id].children.append(new_id)
                new_nodes.append(child)
                child_sample_map[new_id] = k_idx

            # Remove the original split node
            del child_sample_map[best_node_id]
            # Remove from parent's children list
            if parent_id is not None:
                nodes[t - 1][parent_id].children = [
                    c for c in nodes[t - 1][parent_id].children
                    if c != best_node_id
                ]

        # Re-index new_nodes sequentially
        for new_id, node in enumerate(new_nodes):
            node.node_id = new_id
        nodes.append(new_nodes)

        # Update leaf_sample_indices for next stage
        leaf_sample_indices = {node.node_id: child_sample_map.get(node.node_id, np.array([], dtype=int))
                               for node in new_nodes}

    # Normalise probabilities at each stage to sum to 1
    for t_nodes in nodes:
        total = sum(nd.probability for nd in t_nodes)
        if total > 0:
            for nd in t_nodes:
                nd.probability /= total

    return ScenarioTree(T=T, H=H, nodes=nodes)


def sample_paths_from_tree(
    tree: ScenarioTree,
    n: int,
    rng: np.random.Generator | None = None,
) -> list[list[ScenarioNode]]:
    """
    Sample n scenario paths from the tree by following probabilities.

    Returns list of n paths, each path being a list of ScenarioNode (one per stage).
    """
    if rng is None:
        rng = np.random.default_rng(0)

    paths = []
    for _ in range(n):
        path = [tree.nodes[0][0]]
        for t in range(1, tree.T + 1):
            parent = path[-1]
            children = [tree.nodes[t][c] for c in parent.children if c < len(tree.nodes[t])]
            if not children:
                break
            probs = np.array([c.probability for c in children])
            probs /= probs.sum()
            chosen = rng.choice(len(children), p=probs)
            path.append(children[chosen])
        paths.append(path)
    return paths
