# Measurements of the Known limitations page

The numbers of `doc/docs/14_limitations.md`, on the Finse example of
[TopoPyScale_examples](https://github.com/ArcticSnow/TopoPyScale_examples) (October to December 2018).

```bash
cp -r doc/limitations ~/limits && cd ~/limits
ln -s <TopoPyScale_examples>/ex1_norway_finse/inputs inputs
./run_all.sh
```

- `config.yml`: the base configuration; `run_one.py` runs it with the overrides of a run, `runwrap.py` prints its
  wall time and peak memory.
- `make_pixels.py`: 4000 random pixels of the DEM, downscaled one by one as the reference of `analyse_clusters.py`
  (TopoSUB clusters against their pixels).
- `analyse_station.py`: Finsevatne (SN25830) against the observations of MET Norway in `inputs/obs/`.
- `analyse_mapping.py`: the same pixels against the clusters mapped crisp and fuzzy with `mp.to_grid()`, for
  [Crisp or fuzzy mapping](../docs/07_features.md#crisp-or-fuzzy-mapping) (period means and totals, hourly shortwave).

Times and memory depend on the machine (the page: 2 CPUs, 7 GB).
