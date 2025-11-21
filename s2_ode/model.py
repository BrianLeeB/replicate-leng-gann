"""
PyTorch implementation of the Strategic Spatial Neural ODE (S2-ODE) from
“Revenue-Centered Delivery Time Presentation on Platforms: A Spatial Neural ODE Approach”.

Key components follow the paper’s Section 3:
    - Temporal sinusoidal encoding (Eq. 2)
    - Multi-graph spatial-temporal attention encoder (Eq. 3–8)
    - Variational latent initial states for origin/destination nodes and OD edges (Eq. 9–10)
    - Coupled ODE dynamics for nodes and edges (Eq. 12–13)
    - Order-level decoder (Eq. 14)
    - Revenue-centered asymmetric loss (pinball-style, Eq. after 14)

The code is organized as reusable modules; plug in your data loader that supplies:
    - dynamic edge weights over time (average delivery times) for A^D_t
    - static inverse-distance graphs for origin/destination
    - per-center temporal features X_t
    - order-level features ξ_{k, j→i} and targets y_{k, j→i}
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Tuple

import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence
from torchdiffeq import odeint

Tensor = torch.Tensor


# ---------------------------------------------------------------------------#
# Utilities
# ---------------------------------------------------------------------------#


class TemporalEncoding(nn.Module):
    """Sinusoidal positional encoding for continuous time gaps Δt (Eq. 2)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model

    def forward(self, delta_t: Tensor) -> Tensor:
        """
        delta_t: shape (...,) scalar gaps
        returns: shape (..., d_model)
        """
        device = delta_t.device
        pos = delta_t.unsqueeze(-1)  # (..., 1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, device=device, dtype=delta_t.dtype)
            * (-math.log(10000.0) / self.d_model)
        )
        pe = torch.zeros(*pos.shape[:-1], self.d_model, device=device, dtype=delta_t.dtype)
        pe[..., 0::2] = torch.sin(pos * div_term)
        pe[..., 1::2] = torch.cos(pos * div_term)
        return pe


# ---------------------------------------------------------------------------#
# Encoder: spatial-temporal attention + variational heads
# ---------------------------------------------------------------------------#


class GATLayer(nn.Module):
    """
    Base Graph Attention Layer used in SpatialTemporalGAT.
    Computes attention scores and aggregates messages.
    """
    def __init__(self, d_hidden: int):
        super().__init__()
        self.d_hidden = d_hidden
        # Attention parameters (W2, W3, b)
        self.lin_w2 = nn.Linear(2 * d_hidden, d_hidden, bias=False) # W2
        self.lin_w3 = nn.Linear(1, 1, bias=False) # W3 for edge weights
        self.vec_b = nn.Parameter(torch.empty(d_hidden)) # b
        self.scale_w = nn.Parameter(torch.tensor(0.1)) # stabilizer
        
        self.act = nn.LeakyReLU(0.2)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_w2.weight)
        nn.init.xavier_uniform_(self.lin_w3.weight)
        nn.init.xavier_uniform_(self.vec_b.view(1, -1))

    def forward(self, h_source: Tensor, h_target: Tensor, adj: Tensor) -> Tensor:
        """
        Computes attention scores alpha_{j->i} based on h_j (source) and h_i (target).
        Returns alpha matrix (N, N)
        """
        N = h_source.shape[0]
        # Broadcast for pairwise concatenation [h_j || h_i]
        # h_source (j): (N, 1, d)
        h_j = h_source.unsqueeze(1).expand(N, N, self.d_hidden)
        # h_target (i): (1, N, d)
        h_i = h_target.unsqueeze(0).expand(N, N, self.d_hidden)
        
        cat_ji = torch.cat([h_j, h_i], dim=-1) # (N, N, 2d)
        
        # Score e_{j->i}
        # W2[h_j || h_i] + W3 * w_{j->i}
        edge_w = adj.unsqueeze(-1) # (N, N, 1)
        score = self.lin_w2(cat_ji) + self.lin_w3(edge_w * self.scale_w)
        score = self.act(score) 
        # dot with b^T
        e_ji = torch.einsum("ijd,d->ij", score, self.vec_b)
        
        # Mask missing edges
        mask = (adj != 0)
        e_ji = e_ji.masked_fill(~mask, float("-inf"))
        
        # Softmax over j (neighbors) for each i
        alpha = torch.softmax(e_ji, dim=0) 
        return alpha


class SpatialTemporalGAT(nn.Module):
    """
    Implements Eq. (3)–(8) with separate logic for Origin and Destination streams.
    """

    def __init__(self, d_in: int, d_hidden: int):
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden

        # Shared linear for temporal drift (Eq. 2)
        self.lin_time = nn.Linear(d_in + 1, d_hidden, bias=True)  # W1

        # Attention sub-modules
        self.gat_static_ori = GATLayer(d_hidden) # For Eq 3, 4
        self.gat_static_des = GATLayer(d_hidden) # For Eq 5
        self.gat_dynamic = GATLayer(d_hidden)    # For Eq 6

        # Update transformations
        self.lin_w4_ori = nn.Linear(d_hidden, d_hidden, bias=False) # W4^Ori
        self.lin_w4_des = nn.Linear(d_hidden, d_hidden, bias=False) # W4^Des
        self.lin_w5_ori = nn.Linear(d_hidden, d_hidden, bias=False) # W5^Ori
        self.lin_w6 = nn.Linear(2 * d_hidden, d_hidden, bias=False) # W6

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_time.weight)
        nn.init.zeros_(self.lin_time.bias)
        nn.init.xavier_uniform_(self.lin_w4_ori.weight)
        nn.init.xavier_uniform_(self.lin_w4_des.weight)
        nn.init.xavier_uniform_(self.lin_w5_ori.weight)
        nn.init.xavier_uniform_(self.lin_w6.weight)

    def forward(
        self,
        x: Tensor,
        delta_t: Tensor,
        h_prev_ori: Tensor,
        h_prev_des: Tensor,
        adj_dyn: Tensor,
        adj_static_ori: Tensor,
        adj_static_des: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """
        x: (N, d_in) node features at time t
        h_prev_ori: (N, d_hidden) previous layer hidden state for Origin role
        h_prev_des: (N, d_hidden) previous layer hidden state for Destination role
        """
        N = x.shape[0]
        
        # Eq. 2: Temporal drift / h_hat calculation
        # Note: The paper applies this to h_{i(t)}^{chi, l-1}. 
        # Here we assume x is the raw feature or previous layer output.
        # To follow paper strictly, if l > 1, inputs are hidden states.
        # But paper Eq 2 uses W1 on [h || delta_t].
        
        dt_feat = delta_t.expand(N, 1)
        
        # Apply temporal encoding to inputs (approx. paper logic for h_hat)
        # If this is first layer, x is features. If deeper, x is previous hidden.
        # The paper suggests h_hat is computed from h_{l-1}.
        # Let's treat inputs h_prev_* as the basis for h_hat.
        
        # h_hat_ori (N, d_hidden)
        # For simplicity and dimension matching, we project [h_prev || dt] -> d_hidden
        # If first layer, h_prev is projected from x.
        
        # Helper to apply Eq 2
        def get_h_hat(h_in):
             # If dimensions differ (layer 0), we need a projection first or handle carefully.
             # Assuming h_in is already d_hidden (handled in Encoder loop)
             return F.relu(self.lin_time(torch.cat([h_in, dt_feat], dim=-1))) # + TE(dt) (implicit or added)

        h_hat_ori = get_h_hat(h_prev_ori)
        h_hat_des = get_h_hat(h_prev_des)

        # Eq 8: Update Origin Representations
        # Neighbors in G^S_Ori
        alpha_ori = self.gat_static_ori(h_hat_ori, h_hat_ori, adj_static_ori) # Eq 3, 4
        msg_ori = self.lin_w4_ori(h_hat_ori) # W4^Ori * h_hat
        agg_ori = torch.einsum("ji,jd->id", alpha_ori, msg_ori) # Sum over j
        h_new_ori = h_prev_ori + F.relu(agg_ori) # Eq 8 (simplified activation position)

        # Eq 7: Update Destination Representations
        # Part 1: Static Des Neighbors
        alpha_des = self.gat_static_des(h_hat_des, h_hat_des, adj_static_des) # Eq 5
        msg_des_static = self.lin_w4_des(h_hat_des) # W4^Des * h_hat
        agg_des_static = torch.einsum("ji,jd->id", alpha_des, msg_des_static)
        
        # Part 2: Dynamic Neighbors (j->i via delivery route)
        # Source is Origin (j), Target is Des (i)
        alpha_dyn = self.gat_dynamic(h_hat_ori, h_hat_des, adj_dyn) # Eq 6 (source=Ori, target=Des)
        msg_des_dyn = self.lin_w5_ori(h_hat_ori) # W5^Ori * h_hat_ori (from source j)
        agg_des_dyn = torch.einsum("ji,jd->id", alpha_dyn, msg_des_dyn)

        # Combine (Eq 7)
        # W6 [ agg_dyn || agg_static ]
        combined = torch.cat([agg_des_dyn, agg_des_static], dim=-1)
        h_new_des = h_prev_des + F.relu(self.lin_w6(combined))

        return h_new_ori, h_new_des


class Encoder(nn.Module):
    """
    Creates q_ϕ(z0 | G) for origin and destination centers; then z0 for routes via f2.
    """

    def __init__(self, d_feat: int, d_hidden: int, d_latent: int, num_layers: int = 2):
        super().__init__()
        self.temporal_enc = TemporalEncoding(d_feat)
        
        # Input projection to hidden dimension
        self.input_proj = nn.Linear(d_feat, d_hidden)
        
        self.layers = nn.ModuleList(
            [SpatialTemporalGAT(d_hidden, d_hidden) for _ in range(num_layers)]
        )
        
        # Variational heads for Ori and Des separately
        self.to_mu_ori = nn.Linear(d_hidden, d_latent)
        self.to_logvar_ori = nn.Linear(d_hidden, d_latent)
        
        self.to_mu_des = nn.Linear(d_hidden, d_latent)
        self.to_logvar_des = nn.Linear(d_hidden, d_latent)
        
        self.edge_proj = nn.Linear(2 * d_latent, d_latent)  # f2

    def forward(
        self,
        x_t: Tensor,
        delta_t: Tensor,
        adj_dyn: Tensor,
        adj_static_ori: Tensor,
        adj_static_des: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """
        x_t: (N, d_feat) center features
        delta_t: (1,) or (N,)
        adj_dyn: (N, N) dynamic weights
        adj_static_ori: (N, N) static weights for origin graph
        adj_static_des: (N, N) static weights for destination graph
        
        Returns:
            z0_ori, z0_des (N, d_latent)
            mu_ori, logvar_ori, mu_des, logvar_des
            z0_edges (N, N, d_latent)
        """
        # Initialize h_ori and h_des from x_t
        h = self.input_proj(x_t)
        h_ori = h
        h_des = h
        
        for layer in self.layers:
            h_ori, h_des = layer(
                x_t, delta_t, h_ori, h_des, 
                adj_dyn, adj_static_ori, adj_static_des
            )

        # Variational sampling for Origin
        mu_ori = torch.tanh(self.to_mu_ori(h_ori))
        logvar_ori = self.to_logvar_ori(h_ori).clamp(-5.0, 2.0)
        z0_ori = mu_ori + torch.randn_like(mu_ori) * torch.exp(0.5 * logvar_ori)
        
        # Variational sampling for Destination
        mu_des = torch.tanh(self.to_mu_des(h_des))
        logvar_des = self.to_logvar_des(h_des).clamp(-5.0, 2.0)
        z0_des = mu_des + torch.randn_like(mu_des) * torch.exp(0.5 * logvar_des)

        # Handle NaNs if any
        z0_ori = torch.nan_to_num(z0_ori, 0.0)
        z0_des = torch.nan_to_num(z0_des, 0.0)

        # Edge initial states z0_j->i = f2(z0_j^Ori || z0_i^Des) (Eq 10)
        # Broadcast: j is source (rows), i is target (cols)
        # z0_ori: (N, d) -> (N, 1, d) -> (N, N, d) [dim 1 is i]
        z0_j = z0_ori.unsqueeze(1).expand(-1, z0_ori.size(0), -1)
        # z0_des: (N, d) -> (1, N, d) -> (N, N, d) [dim 0 is j]
        z0_i = z0_des.unsqueeze(0).expand(z0_ori.size(0), -1, -1)
        
        z0_cat = torch.cat([z0_j, z0_i], dim=-1)
        z0_edges = torch.tanh(self.edge_proj(z0_cat))
        
        return z0_ori, z0_des, mu_ori, logvar_ori, mu_des, logvar_des, z0_edges


# ---------------------------------------------------------------------------#
# ODE dynamics (Eq. 12–13)
# ---------------------------------------------------------------------------#


class NodeODEFunc(nn.Module):
    """
    Eq. 12: dZ^{t, chi}/dt = sigma(Q_tilde Z W) - Z
    Applies to both Origin and Destination latent states.
    """
    def __init__(self, d_latent: int):
        super().__init__()
        self.wz = nn.Linear(d_latent, d_latent, bias=False)
        self.act = F.gelu

    def forward(self, t: Tensor, z: Tensor, qtilde: Tensor) -> Tensor:
        """
        z: (N, d_latent) latent node states (generic chi)
        qtilde: (N,N) normalized coupling from edges (Q̃_t)
        """
        # Q_tilde_{ji} is influence from j to i.
        # neighbor_term_i = sum_j Q_{ji} * Z_j
        neighbor_term = torch.einsum("ji,jd->id", qtilde, z)
        dz = self.act(self.wz(neighbor_term)) - z
        return dz


class EdgeODEFunc(nn.Module):
    """
    Eq. 13: dz_{j->i}/dt = f4([z_j^Ori || z_i^Des]) + f5(z_{j->i})
    """
    def __init__(self, d_latent: int):
        super().__init__()
        self.f4 = nn.Sequential(
            nn.Linear(2 * d_latent, d_latent),
            nn.GELU(),
            nn.Linear(d_latent, d_latent),
        )
        self.f5 = nn.Sequential(
            nn.Linear(d_latent, d_latent),
            nn.GELU(),
            nn.Linear(d_latent, d_latent),
        )

    def forward(self, t: Tensor, z_edge: Tensor, z_ori: Tensor, z_des: Tensor) -> Tensor:
        """
        z_edge: (N,N,d)
        z_ori: (N,d)
        z_des: (N,d)
        """
        N = z_ori.size(0)
        # z_j^Ori (source)
        z_j = z_ori.unsqueeze(1).expand(N, N, -1)
        # z_i^Des (target)
        z_i = z_des.unsqueeze(0).expand(N, N, -1)
        
        od_cat = torch.cat([z_j, z_i], dim=-1)
        return self.f4(od_cat) + self.f5(z_edge)


# ---------------------------------------------------------------------------#
# Decoder and loss
# ---------------------------------------------------------------------------#


class Decoder(nn.Module):
    """
    Eq. 14: y_hat = f6(Wy * z_{j->i} + xi_{k})
    """
    def __init__(self, d_latent: int, d_order_feat: int):
        super().__init__()
        self.lin = nn.Sequential(
            nn.Linear(d_latent + d_order_feat, d_latent),
            nn.GELU(),
            nn.Linear(d_latent, 1),
        )

    def forward(self, z_edge: Tensor, order_feat: Tensor) -> Tensor:
        x = torch.cat([z_edge, order_feat], dim=-1)
        return self.lin(x).squeeze(-1)


class RevenueLoss(nn.Module):
    """
    Asymmetric squared pinball loss + KL term.
    Minimizes revenue loss from early/late deliveries.
    """

    def __init__(self, c_early: float, c_late: float):
        super().__init__()
        self.c_early = c_early
        self.c_late = c_late

    def forward(
        self, 
        y_pred: Tensor, 
        y_true: Tensor, 
        mu_ori: Tensor, logvar_ori: Tensor,
        mu_des: Tensor, logvar_des: Tensor
    ) -> Tensor:
        diff = (y_pred - y_true).clamp(-10.0, 10.0)
        # Pinball-style asymmetric loss
        loss_rec = (
            self.c_early * (diff.clamp(min=0) ** 2)
            + self.c_late * ((-diff).clamp(min=0) ** 2)
        ).mean()
        
        # KL divergence to N(0,1) for both Ori and Des distributions
        def kl_loss(mu, logvar):
            mu = torch.nan_to_num(mu, 0.0)
            logvar = torch.nan_to_num(logvar, 0.0)
            q = Normal(mu, torch.exp(0.5 * logvar))
            p = Normal(torch.zeros_like(mu), torch.ones_like(mu))
            return kl_divergence(q, p).mean()

        return loss_rec + kl_loss(mu_ori, logvar_ori) + kl_loss(mu_des, logvar_des)


# ---------------------------------------------------------------------------#
# Full model wrapper
# ---------------------------------------------------------------------------#


class S2ODE(nn.Module):
    """
    End-to-end model wrapper combining encoder, ODE solvers, and decoder.
    """

    def __init__(
        self,
        d_feat: int,
        d_order_feat: int,
        d_hidden: int = 64,
        d_latent: int = 32,
        num_layers: int = 2,
        solver: str = "rk4",
    ):
        super().__init__()
        self.encoder = Encoder(d_feat, d_hidden, d_latent, num_layers)
        self.node_ode = NodeODEFunc(d_latent) # Shared function for Ori and Des dynamics
        self.edge_ode = EdgeODEFunc(d_latent)
        self.decoder = Decoder(d_latent, d_order_feat)
        self.solver = solver
        # f3: Rd -> R in Eq. (11)
        self.f3 = nn.Linear(d_latent, 1, bias=False)

    def forward(
        self,
        x_t: Tensor,
        delta_t: Tensor,
        adj_dyn: Tensor,
        adj_static_ori: Tensor,
        adj_static_des: Tensor,
        times: Tensor,
        order_pairs: Tensor,
        order_feats: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """
        Returns: y_hat, mu_ori, logvar_ori, mu_des, logvar_des
        """
        # 1. Encode
        (z0_ori, z0_des, 
         mu_ori, logvar_ori, 
         mu_des, logvar_des, 
         z0_edges) = self.encoder(x_t, delta_t, adj_dyn, adj_static_ori, adj_static_des)

        N = z0_ori.size(0)

        # 2. Integrate ODE
        def build_q(z_edges: Tensor) -> Tensor:
            # Eq.11: scalar interaction strength per edge, row-normalized
            # q_{ji} = f3(z_{j->i})
            q = torch.tanh(self.f3(z_edges)).squeeze(-1)
            # Normalize over neighbors j (rows) for each i (col) ??
            # Eq 11: D_{jj} = sum_{i} Q_{ji} ?
            # The paper says D_{jj} sums over neighbors of j.
            # And Q_tilde = D^-1 Q.
            # Usually D is degree matrix.
            # Assuming standard row normalization: sum over cols (j) for row (i)?
            # Paper: "sum over neighbors of j".
            # Let's normalize incoming weights for stability.
            d = q.sum(dim=0, keepdim=True).clamp(min=1e-6) # sum over j
            return q / d

        def coupled_ode(t, state):
            # State vector: [z_ori_flat, z_des_flat, z_edge_flat]
            z_ori_flat, z_des_flat, z_edge_flat = state
            
            z_ori = z_ori_flat.view(N, -1)
            z_des = z_des_flat.view(N, -1)
            z_edges = z_edge_flat.view(N, N, -1)
            
            qtilde = build_q(z_edges)
            
            # Eq 12 applied to both
            dz_ori = self.node_ode(t, z_ori, qtilde)
            dz_des = self.node_ode(t, z_des, qtilde)
            
            # Eq 13
            dz_edges = self.edge_ode(t, z_edges, z_ori, z_des)
            
            return (
                dz_ori.flatten(), 
                dz_des.flatten(), 
                dz_edges.flatten()
            )

        z_traj = odeint(
            coupled_ode,
            (
                z0_ori.flatten(), 
                z0_des.flatten(), 
                z0_edges.flatten()
            ),
            times,
            method=self.solver,
            options={"step_size": 0.05},
        )
        
        # Extract final state
        # z_traj is tuple of tensors (T, ...)
        _, _, z_edge_traj = z_traj
        z_edges_last = z_edge_traj[-1].view(N, N, -1)

        # 3. Decode
        # gather edge states for each order pair at final time
        o_idx = order_pairs[:, 0].long()
        d_idx = order_pairs[:, 1].long()
        z_edge_orders = z_edges_last[o_idx, d_idx]
        
        y_hat = self.decoder(z_edge_orders, order_feats)
        
        return y_hat, mu_ori, logvar_ori, mu_des, logvar_des
