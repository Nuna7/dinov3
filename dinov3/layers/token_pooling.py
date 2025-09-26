import torch
from torch import nn

class TokenPooling(nn.Module):
    def __init__(
        self, 
        n_storage_tokens: int = 0, 
        method: str = "kmeans",
        K: int = 64, 
        iters: int = 5, 
        use_weights_init: bool = True, 
        eps: float = 1e-6,  
    ):
        super().__init__()
        assert method in ("kmeans", "kmedoids"), f"Method must be 'kmeans' or 'kmedoids', got {method}"
        self.n_storage_tokens = n_storage_tokens
        self.method = method
        self.K = K
        self.iters = int(iters)
        self.use_weights_init = use_weights_init
        self.eps = eps

    def _kmeans_forward(self, tokens: torch.Tensor, weights: torch.Tensor | None = None):
        """K-means implementation (original fast version)."""
        B, L, C = tokens.shape
        S = 1 + self.n_storage_tokens
        special = tokens[:, :S, :]
        patches = tokens[:, S:, :]
        N = patches.shape[1]

        K = min(self.K, N)
        if K >= N:
            return torch.cat([special, patches], dim=1)

        device = tokens.device
        dtype = tokens.dtype

        # Initialize centroids
        if (weights is not None) and self.use_weights_init:
            topk_idx = torch.topk(weights, k=K, dim=1).indices
            idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, C)
            centroids = torch.gather(patches, dim=1, index=idx_exp)
        else:
            rand_idx = torch.randint(0, N, (B, K), device=device)
            idx_exp = rand_idx.unsqueeze(-1).expand(-1, -1, C)
            centroids = torch.gather(patches, dim=1, index=idx_exp)

        # Main iteration loop
        for _ in range(self.iters):
            # Compute distances and assignments
            dists = torch.cdist(patches, centroids, p=2)
            assign = torch.argmin(dists, dim=2)

            # Update centroids using scatter operations
            assign_idx = assign.unsqueeze(-1).expand(-1, -1, C)

            if weights is None:
                # Unweighted case
                sums = torch.zeros((B, K, C), device=device, dtype=dtype)
                sums = sums.scatter_add_(1, assign_idx, patches)
                counts = torch.zeros((B, K, 1), device=device, dtype=dtype)
                ones = torch.ones((B, N, 1), device=device, dtype=dtype)
                counts = counts.scatter_add_(1, assign.unsqueeze(-1), ones)
                denom = counts.clamp(min=self.eps)
                new_centroids = sums / denom
            else:
                # Weighted case
                w = weights.unsqueeze(-1)
                weighted_patches = patches * w
                sums = torch.zeros((B, K, C), device=device, dtype=dtype)
                sums = sums.scatter_add_(1, assign_idx, weighted_patches)
                counts = torch.zeros((B, K, 1), device=device, dtype=dtype)
                counts = counts.scatter_add_(1, assign.unsqueeze(-1), w)
                denom = counts.clamp(min=self.eps)
                new_centroids = sums / denom

            # Handle empty clusters
            empty = (counts.squeeze(-1) == 0)
            if empty.any():
                rand_repl = torch.randint(0, N, (B, K), device=device)
                rand_repl_idx = rand_repl.unsqueeze(-1).expand(-1, -1, C)
                rand_patches = torch.gather(patches, dim=1, index=rand_repl_idx)
                mask = empty.unsqueeze(-1)
                new_centroids = torch.where(mask, rand_patches, new_centroids)

            centroids = new_centroids

        out = torch.cat([special, centroids], dim=1)
        return out

    def _kmedoids_forward(self, tokens: torch.Tensor, weights: torch.Tensor | None = None):
        """K-medoids implementation."""
        B, L, C = tokens.shape
        S = 1 + self.n_storage_tokens
        special = tokens[:, :S, :]
        patches = tokens[:, S:, :]
        N = patches.shape[1]

        K = min(self.K, N)
        if K >= N:
            return torch.cat([special, patches], dim=1)

        device = tokens.device

        # Precompute pairwise distances once for efficiency
        # patches: (B, N, C) -> pairwise_dists: (B, N, N)
        pairwise_dists = torch.cdist(patches, patches, p=2).pow(2)

        # Initialize medoids (same as centroids but must be actual data points)
        if (weights is not None) and self.use_weights_init:
            topk_idx = torch.topk(weights, k=K, dim=1).indices  # (B, K)
            medoid_indices = topk_idx
        else:
            medoid_indices = torch.randint(0, N, (B, K), device=device)

        # Main iteration loop
        for _ in range(self.iters):
            # Get current medoids
            idx_exp = medoid_indices.unsqueeze(-1).expand(-1, -1, C)
            medoids = torch.gather(patches, dim=1, index=idx_exp)  # (B, K, C)

            # Assignment step: find closest medoid for each patch
            dists = torch.cdist(patches, medoids, p=2).pow(2)  # (B, N, K)
            assignments = torch.argmin(dists, dim=2)  # (B, N)

            # Update step: for each cluster, find the medoid that minimizes total distance
            new_medoid_indices = torch.zeros_like(medoid_indices)

            for b in range(B):
                for k in range(K):
                    # Find all points assigned to cluster k
                    cluster_mask = (assignments[b] == k)
                    cluster_members = torch.nonzero(cluster_mask, as_tuple=False).squeeze(1)
                    
                    if cluster_members.numel() == 0:
                        # Empty cluster - keep current medoid or pick random
                        new_medoid_indices[b, k] = medoid_indices[b, k]
                        continue
                    
                    if cluster_members.numel() == 1:
                        # Only one member - it's the medoid
                        new_medoid_indices[b, k] = cluster_members[0]
                        continue

                    # Find best medoid within cluster
                    # For each candidate, compute sum of distances to all cluster members
                    cluster_pairwise = pairwise_dists[b][cluster_members][:, cluster_members]
                    
                    if weights is None:
                        # Unweighted: minimize sum of distances
                        total_dists = cluster_pairwise.sum(dim=1)
                    else:
                        # Weighted: minimize weighted sum of distances
                        cluster_weights = weights[b, cluster_members]  # (m,)
                        total_dists = (cluster_pairwise * cluster_weights.unsqueeze(0)).sum(dim=1)
                    
                    best_local_idx = torch.argmin(total_dists)
                    new_medoid_indices[b, k] = cluster_members[best_local_idx]

            # Check for convergence
            if torch.equal(medoid_indices, new_medoid_indices):
                break
            medoid_indices = new_medoid_indices

        # Final medoids
        idx_exp = medoid_indices.unsqueeze(-1).expand(-1, -1, C)
        final_medoids = torch.gather(patches, dim=1, index=idx_exp)

        out = torch.cat([special, final_medoids], dim=1)
        return out

    def forward(self, tokens: torch.Tensor, weights: torch.Tensor | None = None):
        """
        Forward pass supporting both K-means and K-medoids.
        
        Args:
            tokens: (B, L, C) where first 1 + n_storage_tokens tokens are special
            weights: optional (B, N) aligned to patch tokens only
            
        Returns:
            pooled_tokens: (B, S + K, C) where S = 1 + n_storage_tokens
        """
        if self.method == "kmeans":
            return self._kmeans_forward(tokens, weights)
        else:  # kmedoids
            return self._kmedoids_forward(tokens, weights)