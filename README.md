# Boundary Growth and Bulk Relaxation

This repository contains a research note and reproducibility code for:

**Boundary Growth and Bulk Relaxation: A Hyperbolic-Parabolic View of Generative Models**

The central claim is modest: many generative procedures can be compared by their
update geometry. Autoregressive generation grows a committed boundary, while
diffusion, flow, and masked procedures keep more of the state revisable through
bulk relaxation. The paper proposes birth/transport/relaxation language and a
few computable diagnostic indices for making that comparison precise.

## What Is Included

- `paper/boundary_bulk_update_geometry_v05.pdf`: compiled paper.
- `paper/main.tex`: LaTeX source.
- `paper/table_btr.py`: script that regenerates the BTR summary table.
- `paper/neural_btr.py`: toy learned-sampler experiment.
- `paper/figures/gauss.py`: exact Gaussian diagnostic figures.
- `paper/figures/experiment_suite.py`: parity and experiment-suite figures.
- CSV files backing the generated tables, trajectories, and figures.

## Reproduce

Install Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

Regenerate figures and tables:

```powershell
cd paper
python table_btr.py
python neural_btr.py
python figures\gauss.py
python figures\experiment_suite.py
```

Compile the paper with `pdflatex`:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## Boundary Of The Claim

This is not a frontier-model benchmark paper, not a new theorem about all
generative models, and not a claim that the PDE perspective on diffusion is new.
The related PDE-diffusion paper by Liu and Zuazua is treated as peer work; this
repository focuses on a discrete update-geometry comparison between boundary
commitment and bulk revision.

The experiments are exact or toy-scale diagnostics. They are intended to make
the vocabulary falsifiable and calculable, not to settle model-class superiority.

## Paper And Code Licensing

The code in this repository is released under the MIT license. The paper text
and figures are copyright Ethan Huang unless separately licensed.
