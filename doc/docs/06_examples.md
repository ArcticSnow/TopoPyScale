# Examples

The repository [TopoPyScale_examples](https://github.com/ArcticSnow/TopoPyScale_examples) holds four downscaling projects: 1) Finse, Norway, 2) Retezat, Romania, 3) Davos, Switzerland, and 4) a template for SLURM clusters. Jupyter Notebooks are available for Example 1: [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/ArcticSnow/TopoPyScale_examples/HEAD). The other examples need your own Python environment.

Short tutorials answering one question each (how many clusters, which wind option, how good is the forcing at a station) are planned in the [Gallery](15_gallery.md).

Each example has a short `config.yml` (every key not given takes its default, see [Project Configuration](03_configurationFile.md)) and a Python script that runs it and plots some results. They follow TopoPyScale 1.2; for earlier versions, see the README of the repository.

| Example | ERA5 | Runs offline |
|---|---|---|
| `ex1_norway_finse` | Oct-Dec 2018 in `inputs/climate/` | yes |
| `ex2_romania_retezat` | fetched from the CDS (Jan 2020 - Aug 2021) | no |
| `ex3_switzerland_davos` | Jan 2020 in `inputs/climate/` | yes |
| `ex4_slurm_cluster` | fetched from the CDS (1999-2022) | no, a template for SLURM clusters |

**ERA5 from the CDS:** examples 2 and 4 download ERA5 from the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/). Depending on the amount of data requested and the load of the servers, it may take up to a few days. The `cdsapi` credentials must be set as indicated in the [install](./01_install.md) section. Stopped, a run fetches only what is still missing.

## Getting the Example Material

The examples (about 32 MB) hold the DEMs, the configuration files, and the ERA5 files of examples 1 and 3:

```bash
git clone https://github.com/ArcticSnow/TopoPyScale_examples
cd TopoPyScale_examples
conda env create -f environment.yml
conda activate downscaling
```

## Running an Example

In the folder of an example, run its script (`python pipeline_spatial.py`), or the project from a terminal:

```bash
cd ex1_norway_finse/
topopyscale check config_spatial.yml     # the config, and the state of the outputs
topopyscale run config_spatial.yml       # every step, then the exports of outputs.exports
```

In Python, `mp.run()` does the same. Run again, a project reuses the outputs that are up to date, and after a change of the config it recomputes only what the change affects: `mp.status()` (or `topopyscale status`) tells which outputs are out of date and why. `outputs/reproduce.yml` holds the complete configuration and the TopoPyScale that made the outputs (see [Quick Start](02_quickstart.md)).

## Finse, Norway

### Site Description
Finse is located at 1200 m above sea level in Southern Norway. The site is equipped with a large set of instruments for weather, snow, carbon fluxes and others. A full description of the instrumentation is available on the [UiO website](https://www.mn.uio.no/geo/english/research/groups/latice/infrastructure/). This example can be run for a specific point (weather station) or in a spatialized way (TopoSUB). ERA5 of October to December 2018 is in `inputs/climate/`: the example runs without downloading anything.

### How to run the example

**Online Binder Notebook**: [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/ArcticSnow/TopoPyScale_examples/HEAD)

**Otherwise run locally**, in the folder `ex1_norway_finse/`:

- `pipeline_test.py` (`config_test.yml`): 5 clusters, a quick test of an installation;
- `pipeline_spatial.py` (`config_spatial.yml`): 15 clusters, a map of the mean air temperature, the export to FSM, then optionally FSM runs (see Davos below for FSM);
- `pipeline_point.py` (`config_point.yml`): the weather station of Finsevatne, exported to CryoGrid;
- `ex1_norway.ipynb`: the steps one by one, plots, and a change of the number of clusters;
- `compare_downscaling_to_observation.ipynb`: the downscaled time series against the observations of Finsevatne.

Each config writes its outputs to its own folder (`outputs/test/`, `outputs/spatial/`, `outputs/point/`). In an IPython console:

```python
from TopoPyScale import topoclass as tc

mp = tc.Topoclass('./config_spatial.yml')
mp.run()          # ERA5, DEM parameters, clusters, horizons, downscaling, and the FSM export of outputs.exports

mp.plot.map_variable(time_step=1, var='t')
import matplotlib.pyplot as plt
plt.show()
```

The steps can also be run one by one, as in the notebook:

```python
mp.get_era5()
mp.compute_dem_param()
mp.extract_topo_param()
mp.compute_horizon()
mp.downscale_climate()
mp.export('cryogrid')      # netcdf files for CryoGrid, one per cluster
```

This example stores the downscaled climate as time series, one per cluster, in `outputs/spatial/downscaled/down.zarr` (`mp.downscaled`). The function `mp.plot.map_variable()` maps the time series of the clusters to the cells of the DEM in each cluster.

The point version downscales to the weather stations of a `.csv` file of `inputs/dem/`:
```csv
Name,stn_number,latitude,longitude,x,y
Finsevatne,SN25830,60.5938,7.527,419320.867306002,6718447.86246835
```
The file needs the columns `x` and `y`, in the projection of the DEM (`dem.epsg` of `config_point.yml`), and the points must lie on the DEM. `sampling.points.name_column` gives the name of each point (`stn_number`).

## Retezat Range, Romania

This example performs climate downscaling with the TopoSUB routine for spatial downscaling: 50 clusters of a 90 m DEM in the Stereo 70 projection, January 2020 to August 2021, exported to CryoGrid. Retezat is a mountain range in the Romanian Southern Carpathians. ERA5 is fetched from the CDS.

```bash
cd ex2_romania_retezat/
topopyscale run config.yml       # or: python pipeline.py
```

## Davos, Switzerland

This example demonstrates `TopoPyScale` for the area of Davos: 100 clusters of a 30 m DEM, January 2020. It downscales climate, and performs simulations with the snow model [FSM](https://github.com/RichardEssery/FSM/tree/master).

### Site Description
Davos is located in South-Eastern Switzerland.

### Prerequisites to this example: install [FSM](https://github.com/RichardEssery/FSM/tree/master)

The first step is to compile FSM from the source code (instructions for Linux). For this you'll need gfortran installed.
```bash
# if gfortran is not installed
sudo apt-get install gfortran

# then:
git clone git@github.com:RichardEssery/FSM.git
cd FSM
sh compil.sh
cp FSM path/to/TopoPyScale_examples/ex3_switzerland_davos/
```

### How to run the example

```bash
cd ex3_switzerland_davos/
python run.py
```

ERA5 of January 2020 is in `inputs/climate/`, on a grid shifted from the ERA5 grid: `run.py` converts it once to the zarr store `inputs/climate/ERA5.zarr`. It then runs the project with `mp.run()`: DEM parameters and clusters (with a map of the clusters, and `outputs/landform.tif`), horizons, downscaling, and the export to FSM of `outputs.exports`. It plots the air temperature, runs FSM for each cluster if `./FSM` exists, and maps the snow depth at the end of the month:

```python
from TopoPyScale import sim_fsm as sim

sim.fsm_sim_parallel(fsm_input='outputs/FSM_pt_*.txt', fsm_nconfig=31, fsm_nave=24, fsm_exec='./FSM', n_core=4)
df = sim.agg_by_var_fsm(var='snd', fsm_path='./fsm_sims')          # daily snow depth, one column per cluster
grid, lats, lons = sim.topo_map_sim(df.iloc[[-1]], n_decimals=3)   # on the grid of outputs/landform.tif
```

Outputs of FSM simulations are stored in `fsm_sims/`. Columns of the text file are:

| Column# | Variable | Units  | Description       |
|---------|----------|--------|-------------------|
| 0       | year     | years  | Year              |
| 1       | month    | months | Month of the year |
| 2       | day      | days   | Day of the month  |
| 3       | hour     | hours  | Hour of the day   |
| 4       | alb      | -      | Effective albedo  |
| 5       | Rof      | kg m<sup>-2</sup> | Cumulated runoff from snow    |
| 6       | snd      | m      | Average snow depth                       |
| 7       | SWE      | kg m<sup>-2</sup> | Average snow water equivalent |
| 8       | Tsf      | &deg;C | Average surface temperature              |
| 9       | Tsl      | &deg;C | Average soil temperature at 20 cm depth  |

## SLURM Cluster

The folder `ex4_slurm_cluster` is a template for SLURM clusters, to adapt to yours (paths, partition, account). A master job fetches ERA5 for the whole period and computes the DEM parameters, clusters and horizons (`mp.run(until='horizons')`); an array of worker jobs then downscales one hydrological year each, in its own folder, and runs FSM. TopoPyScale can also downscale a project of any length in one job, by blocks of points and time steps: the README of the examples describes when to split.
