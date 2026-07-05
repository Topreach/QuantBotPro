"""
Hierarchical Risk Parity (HRP) Optimizer
=========================================
Implements the Hierarchical Risk Parity algorithm by Marcos López de Prado.
Uses hierarchical clustering to build a diversified portfolio that is
robust to estimation errors in the covariance matrix.

Key advantages over traditional MPT:
- More stable weights (less sensitive to estimation errors)
- Better out-of-sample performance
- Naturally handles singular covariance matrices
- Produces intuitive, interpretable allocations
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

logger = logging.getLogger(__name__)


@dataclass
class HRPResult:
    """Result of HRP optimization."""
    weights: Dict[str, float]
    clusters: List[List[str]]
    cluster_linkage: Optional[np.ndarray]
    portfolio_variance: float
    portfolio_volatility: float
    diversification_ratio: float
    concentration: float  # Herfindahl index (1/n = max diversification)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "weights": self.weights,
            "clusters": self.clusters,
            "portfolio_variance": self.portfolio_variance,
            "portfolio_volatility": self.portfolio_volatility,
            "diversification_ratio": self.diversification_ratio,
            "concentration": self.concentration,
        }


class HRPOptimizer:
    """
    Hierarchical Risk Parity optimizer.
    
    The algorithm:
    1. Computes a correlation-based distance matrix
    2. Performs hierarchical clustering (ward linkage)
    3. Recursively allocates risk parity across clusters
    4. Produces weights that are robust to estimation errors
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        
        # Clustering parameters
        self._linkage_method = self._config.get("linkage_method", "ward")
        self._distance_metric = self._config.get("distance_metric", "correlation")
        
        # Allocation parameters
        self._risk_measure = self._config.get("risk_measure", "variance")  # variance, std, var
        
        # Weight constraints
        self._min_weight = self._config.get("min_weight", 0.0)
        self._max_weight = self._config.get("max_weight", 0.4)

    def optimize(
        self,
        returns: pd.DataFrame,
        covariance_matrix: Optional[pd.DataFrame] = None,
    ) -> HRPResult:
        """
        Run HRP optimization.
        
        Args:
            returns: Asset return time series (columns = assets)
            covariance_matrix: Optional pre-computed covariance matrix
            
        Returns:
            HRPResult with optimized weights
        """
        assets = returns.columns.tolist()
        n_assets = len(assets)
        
        if n_assets < 2:
            raise ValueError("Need at least 2 assets for optimization")
        
        # Compute covariance and correlation
        if covariance_matrix is not None:
            cov = covariance_matrix.loc[assets, assets].values
            corr = self._cov_to_corr(cov)
        else:
            cov = returns.cov().values
            corr = returns.corr().values
        
        # Step 1: Compute distance matrix
        dist = self._compute_distance_matrix(corr)
        
        # Step 2: Hierarchical clustering
        linkage_matrix = self._cluster(dist)
        
        # Step 3: Quasi-diagonalization
        sorted_idx = self._quasi_diagonalize(linkage_matrix, n_assets)
        
        # Step 4: Recursive bisection
        weights = self._recursive_bisection(sorted_idx, cov)
        
        # Apply constraints
        weights = self._apply_constraints(weights)
        
        # Compute portfolio metrics
        port_variance = float(np.dot(weights, np.dot(cov, weights)))
        port_vol = float(np.sqrt(port_variance))
        
        # Diversification ratio
        weighted_vol = np.dot(weights, np.sqrt(np.diag(cov)))
        div_ratio = float(weighted_vol / (port_vol + 1e-8))
        
        # Concentration (Herfindahl index)
        concentration = float(np.sum(weights ** 2))
        
        # Extract clusters
        clusters = self._extract_clusters(linkage_matrix, assets)
        
        return HRPResult(
            weights={assets[i]: float(weights[i]) for i in range(n_assets)},
            clusters=clusters,
            cluster_linkage=linkage_matrix,
            portfolio_variance=port_variance,
            portfolio_volatility=port_vol,
            diversification_ratio=div_ratio,
            concentration=concentration,
        )

    def _cov_to_corr(self, cov: np.ndarray) -> np.ndarray:
        """Convert covariance matrix to correlation matrix."""
        std = np.sqrt(np.diag(cov))
        outer_std = np.outer(std, std)
        return cov / (outer_std + 1e-8)

    def _compute_distance_matrix(self, corr: np.ndarray) -> np.ndarray:
        """
        Compute distance matrix from correlation matrix.
        d(i,j) = sqrt(2 * (1 - ρ(i,j)))
        """
        dist = np.sqrt(2 * (1 - corr))
        
        # Ensure symmetry and non-negative
        dist = (dist + dist.T) / 2
        dist = np.clip(dist, 0, None)
        
        # Set diagonal to 0
        np.fill_diagonal(dist, 0)
        
        return dist

    def _cluster(self, dist: np.ndarray) -> np.ndarray:
        """Perform hierarchical clustering."""
        # Convert to condensed form
        condensed = squareform(dist, checks=False)
        
        # Perform clustering
        linkage_matrix = linkage(condensed, method=self._linkage_method)
        
        return linkage_matrix

    def _quasi_diagonalize(
        self, linkage_matrix: np.ndarray, n_assets: int
    ) -> List[int]:
        """
        Quasi-diagonalization: reorder assets to group similar ones together.
        Follows the order of the hierarchical clustering tree.
        """
        # Start with individual assets
        order = list(range(n_assets))
        
        # Process clusters bottom-up
        for i in range(linkage_matrix.shape[0]):
            cluster_a = int(linkage_matrix[i, 0])
            cluster_b = int(linkage_matrix[i, 1])
            
            # Find positions in current order
            if cluster_a < n_assets:
                idx_a = order.index(cluster_a)
                items_a = [cluster_a]
            else:
                # Find all items in this cluster
                idx_a = None
                items_a = []
                for j, item in enumerate(order):
                    if self._in_cluster(item, cluster_a, linkage_matrix, n_assets):
                        if idx_a is None:
                            idx_a = j
                        items_a.append(item)
            
            if cluster_b < n_assets:
                idx_b = order.index(cluster_b)
                items_b = [cluster_b]
            else:
                idx_b = None
                items_b = []
                for j, item in enumerate(order):
                    if self._in_cluster(item, cluster_b, linkage_matrix, n_assets):
                        if idx_b is None:
                            idx_b = j
                        items_b.append(item)
            
            # Merge clusters in order
            if idx_a is not None and idx_b is not None:
                if idx_a < idx_b:
                    new_order = items_a + items_b
                else:
                    new_order = items_b + items_a
                
                # Replace items in order
                for item in items_a + items_b:
                    order.remove(item)
                order.insert(min(idx_a if idx_a is not None else 0, idx_b if idx_b is not None else 0), n_assets + i)
        
        # Replace cluster indices with actual asset indices
        final_order = []
        for item in order:
            if item < n_assets:
                final_order.append(item)
            else:
                # Expand cluster
                cluster_items = self._get_cluster_items(item, n_assets, linkage_matrix)
                final_order.extend(cluster_items)
        
        return final_order

    def _in_cluster(
        self, item: int, cluster: int,
        linkage_matrix: np.ndarray, n_assets: int
    ) -> bool:
        """Check if an item belongs to a cluster."""
        if item == cluster:
            return True
        if cluster < n_assets:
            return item == cluster
        
        cluster_idx = cluster - n_assets
        if cluster_idx >= linkage_matrix.shape[0]:
            return False
        
        left = int(linkage_matrix[cluster_idx, 0])
        right = int(linkage_matrix[cluster_idx, 1])
        
        return self._in_cluster(item, left, linkage_matrix, n_assets) or \
               self._in_cluster(item, right, linkage_matrix, n_assets)

    def _get_cluster_items(
        self, cluster: int, n_assets: int, linkage_matrix: np.ndarray
    ) -> List[int]:
        """Get all asset indices in a cluster."""
        if cluster < n_assets:
            return [cluster]
        
        cluster_idx = cluster - n_assets
        if cluster_idx >= linkage_matrix.shape[0]:
            return []
        
        left = int(linkage_matrix[cluster_idx, 0])
        right = int(linkage_matrix[cluster_idx, 1])
        
        return (self._get_cluster_items(left, n_assets, linkage_matrix) +
                self._get_cluster_items(right, n_assets, linkage_matrix))

    def _recursive_bisection(
        self, sorted_idx: List[int], cov: np.ndarray
    ) -> np.ndarray:
        """
        Recursive bisection: allocate risk parity across clusters.
        """
        n_assets = len(sorted_idx)
        weights = np.ones(n_assets)
        
        def _bisect(items: List[int], w: np.ndarray):
            if len(items) == 1:
                return
            
            # Split into two clusters
            mid = len(items) // 2
            left = items[:mid]
            right = items[mid:]
            
            # Compute cluster variances
            var_left = self._get_cluster_variance(left, cov)
            var_right = self._get_cluster_variance(right, cov)
            
            # Allocate inversely to variance
            alpha = 1 - var_left / (var_left + var_right)
            
            # Apply allocation
            for i in left:
                w[i] *= alpha
            for i in right:
                w[i] *= (1 - alpha)
            
            # Recurse
            _bisect(left, w)
            _bisect(right, w)
        
        _bisect(sorted_idx, weights)
        
        # Normalize to sum to 1
        weights = weights / (weights.sum() + 1e-8)
        
        return weights

    def _get_cluster_variance(self, items: List[int], cov: np.ndarray) -> float:
        """Compute variance of a cluster (as if it were a single asset)."""
        if len(items) == 1:
            return float(cov[items[0], items[0]])
        
        # Use equal weights within cluster
        w = np.ones(len(items)) / len(items)
        cluster_cov = cov[np.ix_(items, items)]
        return float(np.dot(w, np.dot(cluster_cov, w)))

    def _apply_constraints(self, weights: np.ndarray) -> np.ndarray:
        """Apply weight constraints."""
        # Clip to bounds
        weights = np.clip(weights, self._min_weight, self._max_weight)
        
        # Renormalize
        weights = weights / (weights.sum() + 1e-8)
        
        return weights

    def _extract_clusters(
        self, linkage_matrix: np.ndarray, assets: List[str]
    ) -> List[List[str]]:
        """Extract cluster assignments from linkage matrix."""
        if linkage_matrix.shape[0] == 0:
            return [[a] for a in assets]
        
        # Use distance threshold to form clusters
        max_dist = linkage_matrix[-1, 2] * 0.5  # Half the max distance
        labels = fcluster(linkage_matrix, t=max_dist, criterion="distance")
        
        clusters: Dict[int, List[str]] = {}
        for i, label in enumerate(labels):
            if i < len(assets):
                clusters.setdefault(int(label), []).append(assets[i])
        
        return list(clusters.values())

    def get_status(self) -> Dict[str, Any]:
        """Get optimizer status."""
        return {
            "linkage_method": self._linkage_method,
            "distance_metric": self._distance_metric,
            "risk_measure": self._risk_measure,
            "min_weight": self._min_weight,
            "max_weight": self._max_weight,
        }
