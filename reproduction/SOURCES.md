# Software and data sources

The model extends OSCAR v4-beta2 with annual forest cohorts and an age-dependent production response. The source implementation retains OSCAR's author and copyright notices. The upstream CeCILL 2.1 licence is included in full. [Upstream OSCAR source](https://github.com/iiasa/OSCAR/tree/cb368fc09d21567dfc8de60f3507694838f9d4f5) · [Licence](../LICENSE)

## Model inputs

- The supplied OSCAR v4-beta2 joint parameter ensemble has parameter-data version 2.0.1. Its NetCDF file and member-order table are included. The distribution records the provider metadata, original checksum and available data-licence information. [Parameter manifest](../inputs/ensemble/manifest.json)
- Historical atmospheric forcing uses the configured OSCAR CMIP7 IAMC_R10 library. Atmospheric inputs for each future are provided alongside the matching land-use inputs. The distributed files contain the regional forcings and request series used for each integration. [OSCAR driver library](https://doi.org/10.5281/zenodo.22709506) · [CMIP7 input4MIPs](https://input4mips-cvs.readthedocs.io/) · [Five-pathway input inventory](../data/processed/forest_age/future/manifest.json)
- Historical land cover and transitions use LUH3 v1.2 from 850. The spatial weights use the 850 forest mask. The regional reduction retains transition direction and extensive area. The future model years 2023–2099 use the corresponding pathway's LUH3 transitions and harvest requests. [Historical LUH3](https://doi.org/10.5281/zenodo.19261724) · [Regional weights](../inputs/spatial/forest850_region_weights.nc)

| Pathway | LUH3 product | Provider record |
|---|---|---|
| H | UofMD-landState-h-3-1-1 | [H land use](https://doi.org/10.5281/zenodo.19354835) |
| HL | UofMD-landState-hl-3-1 | [HL land use](https://doi.org/10.5281/zenodo.22962921) |
| M | UofMD-landState-m-3-1 | [M land use](https://doi.org/10.5281/zenodo.20971086) |
| VL | UofMD-landState-vl-3-1-1 | [VL land use](https://doi.org/10.5281/zenodo.19353397) |
| LN | UofMD-landState-ln-3-1 | [LN land use](https://doi.org/10.5281/zenodo.23816845) |

## Evaluation and figure source data

- The 2020 forest-age evaluation uses 20 realizations of the GAMI v3.1 one-degree age-class fractions. Forest area is reconstructed with compatible pixel counts, and each realization uses its own forest-area denominator. FRA 2025 supplies the area and living-carbon inventories and their coverage. [GAMI one-degree product metadata](https://s3.gfz.de/dog.atlaseo-glm.eo-gridded-data/collections/GAMI_AGECLASS/GAMI_AGECLASS_1deg_v3.1.zarr/.zmetadata) · [FRA data platform](https://fra-data.fao.org/) · [Evaluation inputs](../inputs/evaluation/)
- Stand-age benchmarks include the Tang et al. coefficients and the Luyssaert et al. stand data. The regional forest inventory comparisons use He et al. for the United States and Li et al. for China. [Tang et al.](https://doi.org/10.1073/pnas.1320761111) · [Luyssaert et al.](https://doi.org/10.1038/nature07276) · [He et al.](https://doi.org/10.1029/2010GB003942) · [Li et al.](https://doi.org/10.5194/bg-21-625-2024)
- The site comparisons cover Swedish stands in Krycklan and forest types in Fujian. D-BEN supplies a separate model-ensemble benchmark. Normalization to older stands is implemented in the Fig. 1 plotting code. [Peichl et al.](https://doi.org/10.1111/gcb.16534) · [Li et al., Fujian](https://doi.org/10.5194/bg-22-5705-2025) · [D-BEN](https://doi.org/10.5281/zenodo.15837787) · [Fig. 1 code](../scripts/plot_fig01_fig02.py)

The code licence applies to the software. Third-party data retain their providers' terms. The numerical NetCDF inputs preserve their source bytes. The input inventories use portable paths and identify the distributed files by SHA-256. [Prepared inputs](../data/processed/forest_age/manifest.json) · [Distribution checksums](SHA256SUMS)
