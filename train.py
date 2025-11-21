"""
Example training script for S2-ODE.

This uses a tiny synthetic dataset to illustrate wiring; replace `SyntheticData`
with your own dataloader that emits:
    - x_t: (N, d_feat) latest node features
    - delta_t: scalar time gap since last snapshot
    - adj_dyn: (N,N) dynamic edge weights (e.g., avg delivery time)
    - adj_static_ori: (N,N) static inverse-distance weights for Origin graph
    - adj_static_des: (N,N) static inverse-distance weights for Destination graph
    - times: integration grid, e.g., torch.tensor([0., 1., 2.]) hours
    - order_pairs: (B,2) origin/dest indices
    - order_feats: (B,d_order_feat)
    - y_true: (B,) ground-truth delivery times
"""

import torch
from torch.utils.data import DataLoader, Dataset

from s2_ode import RevenueLoss, S2ODE


class SyntheticData(Dataset):
    def __init__(self, num_nodes=8, num_orders=64, d_feat=4, d_order=3):
        super().__init__()
        self.N = num_nodes
        self.d_feat = d_feat
        self.d_order = d_order
        self.num_orders = num_orders
        self.x_t = torch.randn(num_nodes, d_feat)
        self.delta_t = torch.tensor(1.0)
        
        # Separate static graphs for Ori and Des (can be same for symmetric networks, 
        # but paper implies flexibility)
        stat_ori = torch.rand(num_nodes, num_nodes)
        # Make sparse
        stat_ori[stat_ori < 0.7] = 0
        self.adj_static_ori = (stat_ori + stat_ori.t()) / 2 # undirected approx
        
        stat_des = torch.rand(num_nodes, num_nodes)
        stat_des[stat_des < 0.7] = 0
        self.adj_static_des = (stat_des + stat_des.t()) / 2
        
        self.adj_dyn = torch.rand(num_nodes, num_nodes)
        self.adj_dyn[self.adj_dyn < 0.7] = 0
        # short horizon grid to keep ODE stable on random data
        self.times = torch.linspace(0, 0.2, steps=3)
        # orders
        self.order_pairs = torch.randint(0, num_nodes, (num_orders, 2))
        self.order_feats = torch.randn(num_orders, d_order)
        self.y_true = torch.randn(num_orders) * 0.5 + 2.0  # mock delivery times

    def __len__(self):
        return 1  # single snapshot

    def __getitem__(self, idx):
        return (
            self.x_t,
            self.delta_t,
            self.adj_dyn,
            self.adj_static_ori,
            self.adj_static_des,
            self.times,
            self.order_pairs,
            self.order_feats,
            self.y_true,
        )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = SyntheticData()
    loader = DataLoader(dataset, batch_size=1)

    model = S2ODE(
        d_feat=dataset.d_feat,
        d_order_feat=dataset.d_order,
        d_hidden=64,
        d_latent=32,
    ).to(device)
    criterion = RevenueLoss(c_early=1.0, c_late=1.0)
    optim = torch.optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(3):  # small demo
        for batch in loader:
            (
                x_t,
                delta_t,
                adj_dyn,
                adj_static_ori,
                adj_static_des,
                times,
                order_pairs,
                order_feats,
                y_true,
            ) = [b.to(device) for b in batch]

            # drop batch dimension introduced by DataLoader
            x_t = x_t.squeeze(0)
            delta_t = delta_t.squeeze(0)
            adj_dyn = adj_dyn.squeeze(0)
            adj_static_ori = adj_static_ori.squeeze(0)
            adj_static_des = adj_static_des.squeeze(0)
            times = times.squeeze(0)
            order_pairs = order_pairs.squeeze(0)
            order_feats = order_feats.squeeze(0)
            y_true = y_true.squeeze(0)

            optim.zero_grad()
            # Updated forward return values
            y_hat, mu_ori, logvar_ori, mu_des, logvar_des = model(
                x_t,
                delta_t,
                adj_dyn,
                adj_static_ori,
                adj_static_des,
                times,
                order_pairs,
                order_feats,
            )
            # Updated loss call
            loss = criterion(y_hat, y_true, mu_ori, logvar_ori, mu_des, logvar_des)
            
            loss.backward()
            optim.step()
        print(f"epoch {epoch+1}: loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
