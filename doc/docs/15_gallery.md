# Gallery (*in construction*)

The gallery will hold short tutorials, each answering one question a user of TopoPyScale may have, on a real site, from the configuration to the figure. Where the [Examples](06_examples.md) show how to run a project, the gallery shows what to do with it and how to choose its options.

Each entry will be a folder of [TopoPyScale_examples](https://github.com/ArcticSnow/TopoPyScale_examples) with:

- a `config.yml` holding only the keys that matter for the question;
- a notebook of less than 100 lines, rendered on this page (mkdocs-jupyter);
- its data, less than 20 MB, or the ERA5 request it needs from the CDS;
- a card on this page: the question, the site, the figure.

The entries that run offline will be run every week by the continuous integration, so they stay in step with the code.

## Wish list

None of these is written yet; contributions are welcome (see [Development](08_development.md)). The first ones planned are 2, 3 and 10, then 4.

| # | Question | Site | What it shows | ERA5 |
|---|----------|------|---------------|------|
| 1 | Where is the snow? | Finse | TopoSUB with FSM, a map of snow depth through the season | offline |
| 2 | How good is the forcing at my site? | Finse (Finsevatne), then Col de Porte or Weissfluhjoch | Downscaled against observed, scatter plots with bias and RMSE per variable | CDS |
| 3 | Is a north face colder than a south face? | Finse steep faces, later the Aiguille du Midi | Four faces of a peak with CryoGrid: shortwave and surface temperature | offline |
| 4 | Where does the wind scour and load snow? | Davos | Wind with no terrain correction, Liston and Elder, Helbig: three maps | offline |
| 5 | How cold are the nights in the valley? | Davos | `surface_effect`: night temperature against elevation, with and without | CDS |
| 6 | What does my catchment model need? | Retezat | `t` and `tp` only, area weights, daily temperature and precipitation per elevation band | CDS |
| 7 | How do I force 160 field loggers? | Retezat | Points from a CSV, one export per point | offline |
| 8 | Can I downscale a mountain range on a laptop? | Tian Shan (SLURM) or Écrins | Blocks, memory and resuming a stopped run | CDS |
| 9 | How do I keep a season up to date? | Finse | `mp.status()` before and after adding a month | offline |
| 10 | [How many clusters do I need, crisp or fuzzy?](#10-how-many-clusters-do-i-need-crisp-or-fuzzy) | Finse | Error against cells downscaled one by one, as the number of clusters grows, crisp and fuzzy | offline |

## 10. How many clusters do I need, crisp or fuzzy?

**The question.** TopoSUB downscales a few hundred clusters instead of every cell of the DEM. How many are enough for the variables I need, and does [fuzzy mapping](07_features.md#crisp-or-fuzzy-mapping) let me use fewer? The scores of `mp.search_optimum_number_of_clusters()` (WCSS, Davies-Bouldin, Calinski-Harabasz, elevation RMSE) measure how well the clusters describe the terrain, not the error of the downscaled variables; this tutorial measures that error directly.

**Site and data.** Finse, October to December 2018, the inputs of `ex1_norway_finse`: runs offline, in a few minutes on a laptop (the 4000 reference cells take 21 s, each clustered run less than 10 s, on 2 CPUs).

**Steps.**

1. **A reference.** Draw a few thousand random cells of the DEM (4000 at Finse) and downscale each one as a point (`sampling.method: points`). These are what the clusters stand in for. The reference costs as much as downscaling 4000 clusters, once.
2. **The clustered runs.** Run the same project with `sampling.toposub.n_clusters` at 15, 30, 50, 100, 200, 500 and 1000, each in its own `outputs.directory`. One run serves both mappings: the clusters and their downscaling do not depend on it.
3. **The errors.** For each run, map the clusters onto the DEM, crisp and fuzzy, with `mp.to_grid(..., mapping=...)`, read the maps at the reference cells, and compute the RMSE against the reference: period means of `t`, `SW`, `LW` and `ws`, total `tp`, and hourly `SW` (hourly errors are larger than errors of means).
4. **The figures.** RMSE against the number of clusters, logarithmic x axis, one panel per variable, a line for crisp and one for fuzzy. The time and peak memory of each run in a separate chart. The scores of `search_optimum_number_of_clusters` against the number of clusters, to compare where they and the errors level off.
5. **The choice.** Take the smallest number of clusters whose errors are below what the use can tolerate (for instance 0.2 °C for the mean temperature driving a permafrost model, or 10 W/m² for the hourly shortwave of a snow model), or where the curves flatten out, for each mapping.

**What to expect at Finse.** Errors fall steadily with the number of clusters; fuzzy mapping lowers them by 10 to 25 % from 50 clusters on, and 200 clusters mapped fuzzy give the hourly shortwave of 1000 mapped crisp (table in [Crisp or fuzzy mapping](07_features.md#crisp-or-fuzzy-mapping)). The time of a run barely changes between 15 and 1000 clusters there; on large domains and long periods it grows with the number of clusters.

**Caveats to state in the tutorial.** The reference is the downscaling of each cell, not an observation: the tutorial measures the error of the clustering, which adds to the error of the downscaling itself ([Known limitations](14_limitations.md)). The answer depends on the site, the period and the variables: a domain with more varied terrain needs more clusters.

**Starting material.** `doc/limitations/` of the repository already does steps 1 to 3 for 15, 50, 200 and 1000 clusters (`make_pixels.py`, `run_all.sh`, `analyse_mapping.py`); the tutorial turns it into a notebook and adds the figures.
