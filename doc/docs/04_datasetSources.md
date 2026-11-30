# Dataset Sources

TopoPyScale relies on two main types of data: climate and topographical data. These data can be freely available for your region and we list here a number of public and open access data repository relevant to TopoPyScale.

## Climate data

### ERA5

ERA5 comes in two parts:

- [Hourly Surface level](https://cds.climate.copernicus.eu/cdsapp#!/dataset/reanalysis-era5-land?tab=overview)
- [Hourly pressure levels](https://cds.climate.copernicus.eu/cdsapp#!/dataset/reanalysis-era5-pressure-levels?tab=overview)

#### From Copernicus repository

Copernicus whom generate the ERA5 data is also a portal to download the data. TopoPyScale has a routine to download the data given identification to the cds system has been done.

#### From NCAR GDEX

The [NCAR Geoscience Data Exchange](https://gdex.ucar.edu/datasets/d633000/) (dataset d633000) holds the same ERA5 data as the CDS, with no account, licence or queue. TopoPyScale reads it in place and writes the same zarr store as with the CDS, so the rest of the workflow is unchanged.

```yaml
climate:
  era5:
    data_repository: gdex
    download_threads: 8      # days fetched in parallel, one process each (default 4)
```

Setup:

- On NCAR systems (Derecho, Casper), nothing: the data are read from `/gdex/data/d633000`.
- Elsewhere, the data are read over HTTPS from the Open Science Data Federation (OSDF). Install `aiohttp` (`pip install aiohttp`).

Which one is faster depends on where TopoPyScale runs. GDEX stores pressure levels as one global field per hour and per variable, and accumulated fluxes as global forecast blocks. Whatever the size of the domain, about 6 GB per day (2 TB per year) must be read. On NCAR systems this is a local read, faster than waiting for the CDS. Over the network, the CDS, which cuts the domain on its side, is usually faster, so it stays the default.

Limits: the ERA5 reanalysis only (no ensemble), no `realtime` (GDEX is updated months after ERA5T), and domains across the 180° meridian are not supported. Surface analyses come from the GDEX zarr stores; pressure levels, accumulated fluxes and the surface geopotential from its netCDF4 files.

#### From Google's public archive (no account)

Google keeps a public copy of ERA5, [ARCO-ERA5](https://github.com/google-research/arco-era5), readable by anyone without an account, key, licence or queue. TopoPyScale reads it and writes the same zarr store as with the CDS, so the rest of the workflow is unchanged.

```yaml
climate:
  era5:
    data_repository: google
    download_threads: 8      # days fetched in parallel, one process each (default 4)
```

Setup: nothing but `aiohttp` (`pip install aiohttp`, already there with `xarray[complete]` in most installations). No Google Cloud account or `gcloud` command is needed.

How it reads. The archive keeps the files ERA5 was copied from: one global file per day, variable and pressure level, `raw/date-variable-pressure_level/YYYY/MM/DD/<variable>/<level>.nc` and `raw/date-variable-single_level/YYYY/MM/DD/<variable>/surface.nc`. TopoPyScale does not download them whole. Files of older dates are netCDF-3: TopoPyScale reads their header, then only the latitude rows of the domain, with HTTP range requests. The most recent dates are netCDF-4 files, read with `h5netcdf`, which transfers the chunks that hold the domain. The zarr stores of the archive are not used: they hold one chunk per hour over the whole globe, so a small domain would read them whole.

Volume. Measured on files of the archive's size and layout (global, hourly, 16-bit packed, 49.8 MB each), served locally:

| Domain (with the 0.4° margin) | 1h time step | 3h time step | whole file |
|-------------------------------|--------------|--------------|------------|
| 6 × 8 nodes (Finse)           | 0.44 MB      | 0.16 MB      | 49.8 MB    |
| 11 × 11 nodes (2° × 2°)       | 0.79 MB      | 0.28 MB      | 49.8 MB    |
| 23 × 23 nodes (5° × 5°)       | 1.61 MB      | 0.56 MB      | 49.8 MB    |

Each file is a day of one variable at one level. With 7 pressure levels, a day is 41 files: about 18 MB for Finse at 1h, against 2 GB for the whole files. Whole latitude rows are read (1440 longitudes), so a domain long in longitude costs no more than a square one of the same height. Accumulated fields (precipitation, radiation) are read at every hour, whatever the time step, to be summed.

Limits:

- the ERA5 reanalysis only (no ensemble), and no `realtime`: ERA5T reaches the archive about a week after the date, later than the last day of a realtime period;
- no `total_sky_direct_solar_radiation_at_surface`, so `toposcale.direct_diffuse: era5` needs `cds` or `gdex`;
- domains across the 180° meridian are not supported;
- a file missing from the archive (a day not there yet, a variable it lacks) stops that day only, with an error naming the file; the other days are written, and a rerun fetches only what is missing.

`google_root` reads the same layout elsewhere: a folder (a mirror, or the bucket mounted with `gcsfuse` on a Google Cloud machine), another URL, or a `gs://` path, which is read over HTTPS without credentials.


## Digital Elevation models

**WARNING: At the moment TopoPyScale only accepts projections that are cartesian in the metric system (e.g. UTM)**

### SRTM (global)
[SRTM](https://en.wikipedia.org/wiki/Shuttle_Radar_Topography_Mission) is a global product produced by [NASA](https://www.earthdata.nasa.gov/sensors/srtm). There are 2 basic products available, the 30m and 90m resolution. Useful links to download tiles:

- https://search.earthdata.nasa.gov/search?q=SRTM
- https://www2.jpl.nasa.gov/srtm/
- https://dwtkns.com/srtm30m/

### ArcticDEM (global/Arctic)
[ArcticDEM](https://www.pgc.umn.edu/data/arcticdem/) provides DEMs for the global Arctic region at a fine spatial resolution.

### Copernicus DEM
The European Copernicus program produces a series of digital elevation product based on a number of data sources. These dataset are:
- 10m DEM over Europe including overseas territories: [](https://spacedata.copernicus.eu/collections/copernicus-digital-elevation-model#anchor)
- Global 30m and 90m DEM: [](https://sentinels.copernicus.eu/web/sentinel/-/copernicus-dem-new-direct-data-download-access)

Example downloading the Global 30m Copernicus public DEM for part of the Alps:
```python
from TopoPyScale import fetch_dem as fd

# extent: [East, West, South, North] boundaries.
fd.fetch_copernicus_dem(extent=[7,10,45,47], product='COP-DEM_GLO-30-DGED/2023_1', n_download_threads=5)
```
**Warning**: it may happen the server hangs and the routine will need to be relaunched.
The data are downloaded as `.tar` archive files for each tile. The script will unpack the archive. Then `gdal_merge` can be used to merge all the tiles into one single DEM with the command:

```bash
# Create a text file listing all tiles to merge
ls Copernicus_DSM_*.tif > tile_list.txt

# Merge tiles into one single DEM with -9999 as NaN
gdal_merge.py -init -9999 -o Copernicus_DSM_merged.tif --optfile tile_list.txt
```


## Observation Datasets

- [WMO](https://cds.climate.copernicus.eu/cdsapp#!/dataset/insitu-observations-surface-land?tab=overview) stations (Global)
- Norwegian meteorological Institute [Frost API](https://frost.met.no/index.html) (Norway)
- [NOAA Hourly](https://www.ncei.noaa.gov/maps/hourly/) (Global)
