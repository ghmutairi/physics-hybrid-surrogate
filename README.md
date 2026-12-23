# Physics-Guided Hybrid Surrogate for 2D Transient Diffusion

Industrial R&D portfolio study comparing a **Pure Data-Driven Surrogate** against a **Physics-Guided Hybrid Surrogate (PINN)** and a verified **Finite Difference Method (FDM)** solver for parametric 2D pressure/heat diffusion — the governing PDE behind reservoir simulation, CCUS monitoring, and thermal digital twins.

## 1. Problem (The Bottleneck)
Numerical PDE solvers (such as FDM/FVM reservoir simulators) provide physically accurate trajectories but become computationally expensive when sweeping hundreds or thousands of diffusivity/permeability scenarios for uncertainty quantification or digital twins.

## 2. Constraint
Pure data-driven neural surrogates achieve fast inference (`12.2×` speedup) but **violate governing physics** and collapse outside their training envelope:
- At unseen high diffusivity (`kappa = 0.40, 0.55`), the Data-Only baseline suffers **`50.11%` relative L2 error** and **`4×` higher PDE residual violation** (`1.6010` vs `0.3969`).

## 3. Decision (The Trade-off)
We enforce the governing 2D transient diffusion equation directly inside training via **PyTorch `autograd`** using unlabeled collocation points spanning the full spatiotemporal and parameter domain (`t ∈ [0, 0.12]`, `κ ∈ [0.05, 0.60]`):

`L_hybrid = L_data + lambda_pde * L_PDE + lambda_bc * L_BC_IC`

Both the Data-Only baseline and the Hybrid Physics model use the **exact same `SurrogateNet` architecture** (`4 → [128 Tanh]×4 → 1`), identical optimizer (`Adam, lr=1e-3`), and identical step budget (`2,000` steps) for a strictly fair comparison.

## Governing Equation & Numerical Reference
- **PDE:** `du/dt = kappa * (d^2u/dx^2 + d^2u/dy^2) + q(x, y)` on `(x, y) ∈ [0, 1]^2`, zero Dirichlet BCs, zero IC, localized Gaussian injection source `q(x, y)`.
- **Verified FDM Solver:** Explicit 2D finite differences with strict CFL stability check (`dt <= 0.35 * dx^2 / (4 * kappa)`). Average reference runtime: **`8.89 ms / trajectory`** (10 trajectories in `88.9 ms`).
- **Training Horizon Split:** Models only see FDM labels for `kappa ∈ [0.05, 0.08, 0.12, 0.16, 0.22, 0.28]` and `t <= 0.08`.

## Quantitative Results (Fair Comparison)

| Evaluation Regime | Data-Only Rel L2 ↓ | Hybrid Rel L2 ↓ | Data-Only PDE RMS ↓ | Hybrid PDE RMS ↓ | Speedup vs FDM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Val Interp (`κ ∈ {0.10, 0.20}, t ≤ 0.08`) | 18.07% | **13.72%** | 0.3969 | **0.2959** | **12.2×** (`0.729 ms`) |
| Time Extrap (`t ∈ [0.09, 0.12]`) | 23.04% | **18.68%** | 0.7611 | **0.4254** | **12.2×** (`0.729 ms`) |
| **OOD `κ ∈ {0.40, 0.55}` (All `t`)** | 50.11% | **8.68%** | 1.6010 | **0.2218** | **12.2×** (`0.729 ms`) |

### Key Findings
1. **5.8× Lower OOD Error & 7.2× Less Physics Violation:** On unseen high-diffusivity regimes (`kappa = 0.40, 0.55`), physics regularization cuts relative L2 error by **82.7%** (`50.11% → 8.68%`) and PDE residual RMS by **86.1%** (`1.6010 → 0.2218`).
2. **Stronger Time Extrapolation:** Beyond the training horizon (`t > 0.08`), physics residual drops by **44.1%** (`0.7611 → 0.4254`) and relative L2 error improves from `23.04%` to `18.68%`.
3. **Why OOD `κ` Is More Accurate Than Interpolation:** Physically, high diffusivity smooths spatial gradients rapidly toward the boundaries. Smooth `Tanh` networks represent gentle fields easily, whereas sharp localized peaks at low diffusivity (`κ = 0.05`, max `0.6834` vs `0.1780` at `κ = 0.55`) introduce spectral bias.

## Visual Results

### OOD Parameter Extrapolation (`kappa = 0.55, t = 0.12`)
<img src="./day4_field_comparison_ood.png" width="100%" alt="OOD Field Comparison" />

### Generalization Error, Physics Violation & Energy Conservation
<img src="./day4_metrics_and_drift.png" width="100%" alt="Metrics and Energy Drift" />

### Limitation / Failure Case: Sharp Localized Peak (`kappa = 0.05, t = 0.12`)
At low diffusivity (`kappa = 0.05`), energy concentrates sharply near the injection source. The Hybrid Physics model records **`30.54%`** relative L2 error here due to the spectral bias of smooth `Tanh` MLPs on steep gradients.
<img src="./day4_failure_low_kappa.png" width="100%" alt="Low Kappa Limitation" />

### Reference FDM Solver Snapshots
<img src="./day1_fdm_reference.png" width="100%" alt="FDM Reference" />

## Future Work
- Introduce **Fourier Feature Embeddings** or **SIREN** activations to eliminate spectral bias around sharp low-diffusivity injection peaks.
- Extend from scalar diffusivity `kappa` to spatially heterogeneous permeability fields `kappa(x, y)` using **Fourier Neural Operators (FNO)** or **DeepONet**.
