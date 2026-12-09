# Forest demography shifts regrowth carbon uptake past overshoot peaks

This repository contains the forest-demography extension of OSCAR v4-beta2, a compact Earth system model, and the experiments, analysis code and source data for the study. The model tracks annual forest birth cohorts, their living carbon stocks and their responses to land use across the ten IAMC_R10 regions plus one non-R10 residual region. The experiments compare age-dependent production (H1) with age-invariant production (H0). In both arms, forests age, exchange carbon and respond to disturbance.

## Reproduce the figures

The source tables for all five main figures and five Extended Data figures are included. Use Python 3.13 and the recorded plotting environment. The published typography uses Arial.

```bash
git clone https://github.com/moulai/oscar-forest-age-overshoot.git
cd oscar-forest-age-overshoot
python3.13 -m venv .venv-figures
.venv-figures/bin/python -m pip install -r environment/requirements-redraw.txt
.venv-figures/bin/python reproduce.py
```

Each figure is written to its own directory under `figures/` as SVG, PDF, PNG and TIFF. `reproduce.py --out DIRECTORY` selects another destination. The plotting environment was recorded with CPython 3.13.11.

| Plotting entry point | Figures |
|---|---|
| [Model validation and overshoot](scripts/plot_fig01_fig02.py) | Figs. 1–2 |
| [Stand development, historical change and regional validation](scripts/plot_fig03_ed01_ed02.py) | Fig. 3 and Extended Data Figs. 1–2 |
| [Avoided and displaced clearing](scripts/plot_fig04_fig05.py) | Figs. 4–5 |
| [Five pathways, wood maintenance and management attribution](scripts/plot_ed03_ed04_ed05.py) | Extended Data Figs. 3–5 |

## Run the experiments

The checkout includes the prepared drivers, the joint parameter ensemble and its member order. H0 and H1 each continue their own historical state through 2022. The five CMIP7 pathways are High (H), High-to-Low (HL), Medium (M), Very Low (VL) and Low-to-Negative (LN). The secondary-forest management experiments—avoided clearing (`Cancel`) and displaced clearing (`Shift`)—pair each treatment with its unmanaged baseline under the same pathway and production setting. The integration and extraction commands, expected outputs and computational requirements are in the [experiment guide](reproduction/README.md).

**Code-to-paper terminology key:** `H1` / `H0` = age-dependent / age-invariant NPP; `Cancel` (`retention` tables) = avoided clearing; `Shift` (`redistribution` / `P1` at `<10 yr`) = displaced clearing; `L1`/`L2` and `L3`/`L4` = single-pulse and 20-year staggered 1-ha stand experiments (`H1`/`H0`); `00`/`01`/`10`/`11` = pre-2023 and post-2022 cohort factorial arms.

| Directory | Contents |
|---|---|
| [oscar](oscar/) | OSCAR and the regional annual-cohort model |
| [workflows](workflows/) | Initialization, historical and future integrations, benchmark evaluation and paired analyses |
| [management](management/) | Avoided-clearing (`Cancel`) and displaced-clearing (`Shift`) runners and their member-paired analysis at four age thresholds |
| [sensitivity](sensitivity/) | Stand-depletion sensitivity for selected historical and future cases |
| [inputs](inputs/) | Original joint ensemble, observational benchmarks and regional spatial weights |
| [data/processed/forest_age](data/processed/forest_age/) | Run-ready historical and future forcings, harvest requests, parameters and canopy timescales |
| [scripts](scripts/) | Source-table extraction, member validation and plotting |
| [source_data](source_data/) | Figure source tables, management contrasts and sensitivity results |
| [environment](environment/) | Pinned Python dependencies for the model and the figures |
| [tests](tests/) | Tests of cohort dynamics, production, harvesting and carbon accounting |
| [reproduction](reproduction/) | Simulation commands, scientific data sources and file checksums |

The software uses the CeCILL 2.1 licence. Cite the software and the data products used in your analysis. [Citation metadata](CITATION.cff) · [Software and data attribution](reproduction/SOURCES.md) · [Licence](LICENSE)
