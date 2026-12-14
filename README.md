# HYPERION-QFI

**Non-Markovian Gravitational Memory, Open Krylov Complexity, and Wada Quantum Metrology for Ringdown Spectroscopy in Dark Matter Halos**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Julia](https://img.shields.io/badge/Julia-1.12%2B-9558B2?logo=julia)](https://julialang.org/)
[![CUDA](https://img.shields.io/badge/GPU-CUDA.jl-76B900?logo=nvidia)](https://cuda.juliagpu.org/)
[![DOI](https://zenodo.org/badge/github/1494468127.svg)](https://doi.org/10.5281/zenodo.25139228)


<!-- After enabling this repository on Zenodo and publishing release v1.0.0, paste the Zenodo DOI badge below: -->
<!-- [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) -->

---

## Overview

**HYPERION-QFI** is the computational and analytical verification suite developed at the **Nonlinear Dynamics & Computing Lab (NDC Lab)** to study how hereditary Christodoulou nonlinear gravitational-wave memory acts as a structured non-Markovian reservoir capable of lifting parameter degeneracies in black hole ringdown spectroscopy.

In millihertz gravitational-wave observations, Chandrasekhar dynamical friction from a dark matter spike and fractional shifts in Kerr quasi-normal mode (QNM) overtones produce strongly collinear phase modulations. **HYPERION-QFI** models the full causal chain linking:
1. Secular post-Newtonian inspiral inside a truncated Hernquist–Gondolo–Silk dark matter spike and hereditary Christodoulou nonlinear memory accumulation;
2. Non-autonomous rate-induced tipping (R-tipping) and fractal Wada basin boundary nucleation;
3. Proper-time Time-Convolutionless (TCL2) open quantum dynamics exhibiting transient canonical rate negativity ($\Gamma_k(\tau) < 0$) and Breuer–Laine–Piilo (BLP) quantum information backflow ($\mathcal{N}_{\mathrm{BLP}} > 0$);
4. Bi-orthogonal Lanczos operator spreading in Liouville space ($\mathcal{H}_S \otimes \mathcal{H}_S^*$) and topological Wada–Krylov scaling;
5. Multiparameter Quantum Fisher Information Matrix (QFIM) orthogonalization across the sensitivity bands of **LISA**, **Taiji**, and **TianQin**.

---

## Analytical Results Validated by This Suite

| Result | Section | Core Equation / Phenomenon |
| :--- | :--- | :--- |
| **Proposition 1** | Environmental Crossover & Memory Step | Exact crossover separation $a_{\mathrm{crit}}(\rho_0, \gamma, M)$ balancing 2.5PN radiation reaction against dynamical friction, and perturbative attenuation $\Delta h_{\mathrm{mem}}^{\mathrm{insp}}/\Delta h_{\mathrm{mem}}^{\mathrm{vac}}$. |
| **Proposition 2** | Rate-Induced Tipping Threshold | Non-adiabaticity parameter $\mathcal{A}(a) = |\dot{\Omega}_{\mathrm{orb}}|/\lambda_{\mathrm{saddle}}^2 \ge \mathcal{A}_{\mathrm{crit}}(q, \gamma)$ governing separatrix crossing near collinear Lagrange manifolds $L_{1,2}$. |
| **Theorem 3** | Non-Markovian Sign Reversal | Closed-form canonical TCL2 rates $\Gamma_k(\tau)$ under a damped oscillatory memory kernel and exact transcendental detuning-memory threshold $|\Omega_k - \omega_m|\tau_m > 3.704$ for $\mathcal{N}_{\mathrm{BLP}} > 0$. |
| **Theorem 4** | Wada–Krylov Scaling Law | Linear topological scaling $\lambda_{\mathcal{K}} = \lambda_{\mathrm{Lyap}}(1 - \alpha_{\mathrm{Wada}}/D)(S_{bb}/\ln N_A)$ bounded by the Mandelstam–Tamm Quantum Speed Limit $\tau_{\mathrm{QSL}}^{-1} = 2\Delta E_{\mathrm{eff}}/\hbar$. |
| **Theorem 5** | Bloch-Ball QFIM Orthogonalization | Analytical proof that non-Markovian coherence revival drives the parameter collinearity index $|\cos\Theta_{\mathrm{DM, QNM}}(\tau)| \ll 1$, removing dark-matter--overtone degeneracy. |

---

## Repository Structure

```text
hyperion-qfi/
├── CITATION.cff                  # Automated citation metadata for GitHub and Zenodo
├── LICENSE                       # MIT License
├── README.md                     # Project documentation and reproducibility guide
├── src/
│   └── hyperion_qfi_suite.jl     # Main Julia/CUDA validation and data-generation pipeline
├── scripts/
│   └── plot_hyperion_nature.py   # Publication-grade plotting routines (300–600 DPI)
├── output_wada_krylov/           # Generated CSV datasets for numerical results & figures
├── figures/                      # Exported vector/raster figures for the manuscript
└── manuscript/
    └── hyperion_qfi_draft.tex    # Springer Nature (sn-jnl) LaTeX source
```

---

## Installation & Execution

### 1. Environment Requirements
* **Julia** `1.12+` (with multi-threading enabled via `--threads=auto`)
* **NVIDIA GPU** with CUDA support (`CUDA.jl`, optional — automatic fallback to multi-threaded CPU execution is built in)
* **Python** `3.10+` with `numpy`, `pandas`, `matplotlib`, and `scipy` (for figure generation)

### 2. Install Julia Dependencies

```bash
julia --project=. -e '
using Pkg
Pkg.add(["OrdinaryDiffEq", "QuadGK", "Roots", "CUDA"])
'
```

### 3. Run the Validation & Data Generation Pipeline

```bash
julia --project=. --threads=auto src/hyperion_qfi_suite.jl
```

The script automatically writes all numerical validation tables and phase-space grids into `./output_wada_krylov/`:

* `prop1_memory_attenuation.csv` — Numerical vs. perturbative Christodoulou memory attenuation across $a_0 \le a_{\mathrm{crit}}$.
* `prop2_rtipping_curve.csv` — Radial profile of the non-adiabaticity parameter $\mathcal{A}(a)$ and saddle eigenvalue $\lambda_{\mathrm{saddle}}(a)$.
* `fig1_wada_basin_grid.csv` — 4-basin Poincaré cross-section $(x_0, \dot{x}_0)$ with finite-time Lyapunov exponents ($\lambda_{\mathrm{Lyap}}$).
* `thm3_tcl2_backflow.csv` — Direct numerical quadrature vs. closed-form canonical TCL2 rates $\Gamma_k(\tau)$, Lamb shift $\Delta\Omega_{\mathrm{LS},k}(\tau)$, and BLP trace-distance flux $\sigma(\tau)$.
* `thm4_krylov_evolution.csv` & `thm4_wada_krylov_collapse.csv` — Bi-orthogonal Lanczos evolution of Open Krylov Complexity $\mathcal{K}_{\mathcal{L}}(\tau)$ and data collapse against $S_{bb}/\ln N_A$.
* `thm5_qfim_degeneracy_breaking.csv` — Time evolution of $|\cos\Theta_{\mathrm{DM, QNM}}(\tau)|$ and QFIM condition number $\kappa(\mathcal{F}_Q)$ comparing Markovian (GKSL) and non-Markovian (TCL2) regimes.
* `fig4_detector_qcrb_forecast.csv` — Marginal $1\sigma$ Quantum Cramér–Rao Bound uncertainties $(\Delta\rho_0/\rho_0, \sigma_{\delta\omega_{221}})$ projected for **LISA**, **Taiji**, and **TianQin**.

---

## Citation

If you use **HYPERION-QFI** in your research, please cite the software metadata in [`CITATION.cff`](CITATION.cff) and the associated manuscript:

```bibtex
@software{nonlinear_dynamics_and_computing_lab_2026_25209081,
  author       = {Mauricio A. Ribeiro},
  title        = {ndclabcomputing/HYPERION-QFI: HYPERION-QFI- V1.0.0},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {V1.0.0},
  doi          = {10.5281/zenodo.25209081},
  url          = {https://doi.org/10.5281/zenodo.25209081},
}
```

---

## License

This project is released under the **MIT License**. See [`LICENSE`](LICENSE) for details.
