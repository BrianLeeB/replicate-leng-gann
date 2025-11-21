# S2-ODE (Strategic Spatial Neural ODE)

PyTorch reference implementation of the framework from  
“Revenue-Centered Delivery Time Presentation on Platforms: A Spatial Neural ODE Approach”.

## Components
- **Encoder (Eq. 2–10)**: temporal sinusoidal encoding + spatial-temporal GAT over dynamic (delivery-time) and static (inverse-distance) graphs; variational heads output μ, log σ²; edge initial states via `f2`.
- **Generative ODE (Eq. 11–13)**: coupled node and edge dynamics using `torchdiffeq.odeint`.
- **Decoder (Eq. 14)**: maps edge latent + order features ξ → delivery time.
- **Revenue loss**: asymmetric squared pinball with costs `c_early`, `c_late` + KL term.

## Requirements
```
pip install -r requirements.txt
```

## Quick demo
Run a tiny synthetic example (no real data):
```
python train.py
```
Edit `SyntheticData` in `train.py` to wire real tensors:
- `x_t` (N, d_feat): per-center features at latest snapshot.
- `delta_t`: time gap since prior snapshot.
- `adj_dyn` (N,N): average delivery times at snapshot t.
- `adj_static` (N,N): inverse-distance weights (0 for absent edges).
- `times` (L,): integration grid (e.g., hours from snapshot).
- `order_pairs` (B,2): origin/destination indices for each order.
- `order_feats` (B, d_order_feat): order-level covariates.
- `y_true` (B,): actual delivery times.

## Notes / simplifications
- Nodes and edges are jointly integrated with `torchdiffeq.odeint`; Q̃(t) is recomputed from edge latents at each step.
- `f3` (Eq. 11) is implemented as a learnable linear layer; its output is row-normalized to form `Q̃_t`.
- Loss defaults to symmetric costs; set `c_early ≠ c_late` to reflect asymmetric penalties.

## Folder layout
- `s2_ode/model.py` – core modules.
- `train.py` – minimal training loop / wiring example.
- `requirements.txt` – dependencies.
