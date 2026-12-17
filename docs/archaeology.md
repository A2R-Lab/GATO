# Dataset provenance

Part of the paper's measured data was recovered in June 2026 from development branches that
predate this repository's history: the Figure 4 results, and 23 of 24 cells of a
point-to-point Figure 3 grid. They live under `examples/paper-figures/` and
`examples/benchmarks/data/`, and `reproduce_fig4_hparam.py --replot` redraws Figure 4 from
them without a GPU. The input of the Figure 3 heatmap was not recovered. The
branch-by-branch record is in this file's git history.
