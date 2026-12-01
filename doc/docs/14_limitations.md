# Known limitations

What TopoPyScale does not do, or does poorly, with numbers where they were measured.

The numbers come from the Finse example of [TopoPyScale_examples](https://github.com/ArcticSnow/TopoPyScale_examples) (`ex1_norway_finse`): October to December 2018, ASTER DEM at 100 m (192 × 211 pixels), ERA5 at 0.25° with 12 pressure levels, observations of MET Norway at Finsevatne (station SN25830, 1208 m). They were measured with TopoPyScale 1.3.0 in development (November 2026), on a machine with 2 CPUs and 7 GB of memory. This is one site and one dark season at 60°N: the numbers give orders of magnitude and directions, not a validation. The scripts are in [`doc/limitations/`](https://github.com/ArcticSnow/TopoPyScale/tree/main/doc/limitations) of the repository (`run_all.sh`).

## Cold, calm hours are too warm

TopoPyScale interpolates the air temperature of the ERA5 pressure levels to the elevation of each point. In calm, clear weather a cold layer forms near the ground, in valleys and on flat terrain, thinner than ERA5's levels resolve. The downscaled temperature then follows the free atmosphere and is too warm.

At Finsevatne, the hourly air temperature has a bias of +1.48 °C (RMSE 3.69 °C, r = 0.81, 2208 hours). Almost all of it comes from the calm hours:

| Observed wind | Hours | Bias, default | Bias, `surface_effect.method: redcapp` |
|---------------|-------|---------------|----------------------------------------|
| below 2 m/s   | 469   | +6.22 °C      | +0.93 °C                               |
| 2 to 5 m/s    | 517   | +0.63 °C      | +0.14 °C                               |
| 5 m/s and more | 1222 | +0.01 °C      | +1.10 °C                               |
| all hours     | 2208  | +1.48 °C (RMSE 3.69, r = 0.81) | +0.84 °C (RMSE 1.98, r = 0.95) |

The `redcapp` surface effect (see [Variables and options](12_variables.md)) brings most of the calm-hour error back, at the cost of a warm bias in windy hours here. Measured with the example's DEM as context, which covers 57% of the 15 km window of redcapp (`allow_partial_window: true`); a real project should give a larger `context_dem`. `dreamit` needs a 50 km window, of which the example's DEM covers 5%: not measured.

## Wind is low at exposed sites

The wind is that of ERA5's pressure levels at the elevation of the point, with no sheltering or exposure unless a terrain option is set. At Finsevatne, an open lake shore, the downscaled wind averages 3.0 m/s against 6.0 m/s observed (bias −2.98 m/s, RMSE 4.20, r = 0.83): the timing is right, the speed is half. The `liston_elder` terrain factors do not change it at this station (−3.01 m/s). The ERA5 10 m wind blend (`surface_blend`) and the `helbig` factors need the 10 m wind of ERA5, which the example's files do not hold: not measured here.

## Precipitation is ERA5's

TopoPyScale takes the precipitation of ERA5 at the point, with optional monthly factors of elevation (`climate.precip_lapse_rate`). It has no orographic model and no redistribution by wind. At Finsevatne, with the factors on, 14 weekly sums total 378 mm against 480 mm gauged (−21%; weekly bias −7.3 mm, RMSE 18.4 mm, r = 0.80). Gauges catch less snow than falls, so the shortfall is likely larger.

## TopoSUB clusters stand for terrain classes, not places

A cluster is downscaled once, at its centroid, and each pixel of the cluster takes its values. The clustering groups pixels by position, elevation, slope, aspect and sky view factor (`clustering_features`), not by their horizons, so shading is the hardest to carry. To measure it, 4000 random pixels were downscaled one by one, as points, and compared with the values of their cluster:

| Clusters | 15 | 50 | 200 | 1000 |
|----------|----|----|-----|------|
| Elevation, mean error (m) | 87 | 64 | 46 | 31 |
| Air temperature, 3-month mean: RMSE (°C) | 0.46 | 0.34 | 0.25 | 0.17 |
| Shortwave, 3-month mean: RMSE (W/m²) | 4.5 | 4.1 | 2.9 | 2.3 |
| Shortwave, hourly: RMSE (W/m²) | 15.5 | 14.7 | 11.6 | 9.3 |
| Longwave, 3-month mean: RMSE (W/m²) | 2.8 | 2.1 | 1.5 | 1.0 |
| Wind speed, 3-month mean: RMSE (m/s) | 1.3 | 0.9 | 0.7 | 0.5 |
| Precipitation, 3-month sum: RMSE (mm) | 35 | 27 | 21 | 15 |
| Variance of the pixels explained: t, SW, LW, ws, tp | 43, 27, 51, 57, 62% | 69, 39, 73, 79, 78% | 84, 69, 85, 88, 86% | 92, 81, 93, 94, 93% |

For scale, the 3-month means of the pixels range from −4.4 to −0.8 °C (standard deviation 0.61 °C) and from 12.8 to 50.3 W/m² of shortwave (standard deviation 5.2 W/m²). With 15 clusters, the shortwave of a pixel is barely better than the mean of the domain; it takes about 200 clusters to explain two thirds of its spread. More clusters cost little (next section). With crisp mapping, the default, clusters also give no spatial pattern within a class: a map of the clusters is a map of terrain classes, not a simulation of each pixel, and it jumps where clusters meet. [Fuzzy mapping](07_features.md#crisp-or-fuzzy-mapping) (`sampling.toposub.mapping: fuzzy`) blends the nearest clusters of each cell: it removes the jumps and lowers these errors by 10 to 25 % from 50 clusters on (the hourly shortwave of 200 clusters mapped fuzzy matches 1000 mapped crisp).

## Speed and memory

Complete runs (sky view factor, sampling, horizons, downscaling of `t`, `SW`, `LW`, `ws`, `tp`), 3 months hourly, 2 cores:

| Run | Wall time | Peak memory |
|-----|-----------|-------------|
| 15 clusters | 8 s | 0.50 GB |
| 1000 clusters | 9 s | 0.90 GB |
| 4000 points (downscaling: 8.8 s) | 21 s | 0.87 GB |
| 1000 clusters, all variables, 4 workers (TopoPyScale 1.2, in the comparison with TopoPyScale2) | 19 s | 1.5 GB |

Time grows with the number of points and time steps; memory with the size of a block of points (`toposcale.time_block` splits long periods). Fetching ERA5 is usually the longest step of a new project: the CDS queues requests; NCAR GDEX reads global fields, about 6 GB per day whatever the domain; Google's archive transfers the latitude rows of the domain, 0.44 MB per file for Finse at 1h, about 18 MB per day with 7 pressure levels (see [Dataset Sources](04_datasetSources.md)).

## Not handled

- **Surface types.** Glaciers, forests and lakes can be [extra layers](07_features.md#extra-layers): clusters then never mix them, and each point knows its class. But the downscaling treats them as terrain like any other: no canopy effect on wind, radiation or snow, no roughness by type. Models of the exports may handle them.
- **Snow redistribution.** No transport of snow by wind or avalanches; precipitation falls where ERA5 puts it.
- **DEM projection.** The DEM must be projected, in metres (e.g. UTM).
- **Pressure levels.** The highest level fetched must be above the highest point: TopoPyScale stops with an error otherwise (by default the levels follow the DEM). There is no mode from surface fields only (ERA5-Land).
- **Domains across the 180° meridian**, with NCAR GDEX or Google's archive.
- **Ensembles.** One ERA5 member, the reanalysis; no uncertainty is carried.
