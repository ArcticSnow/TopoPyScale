#!/bin/bash
# The measurements of the Known limitations page (doc/docs/14_limitations.md). Run in a copy of this folder with
# inputs/ of ex1_norway_finse of TopoPyScale_examples (e.g. ln -s <examples>/ex1_norway_finse/inputs inputs).
set -e
python make_pixels.py
for n in 15 50 200 1000; do
  python runwrap.py python run_one.py c$n "{\"sampling.toposub.n_clusters\": $n}" > c$n.log 2>&1; echo "c$n: $(tail -1 c$n.log)"
done
python runwrap.py python run_one.py pixels '{"sampling.method": "points", "sampling.points.csv_file": "'$PWD'/pixels.csv", "sampling.points.name_column": "name"}' > pixels.log 2>&1
echo "pixels: $(tail -1 pixels.log)"
P='"sampling.method": "points", "sampling.points.csv_file": "station_list_dem.csv", "sampling.points.name_column": "stn_number", "outputs.variables": ["t", "ws", "tp", "SW", "LW", "q", "p"]'
python run_one.py st_default "{$P}"
python run_one.py st_liston "{$P, \"toposcale.wind_downscaling.terrain\": \"liston_elder\"}"
python run_one.py st_redcapp "{$P, \"toposcale.surface_effect.method\": \"redcapp\", \"toposcale.surface_effect.allow_partial_window\": true}"
python analyse_clusters.py
python analyse_station.py
python analyse_mapping.py
