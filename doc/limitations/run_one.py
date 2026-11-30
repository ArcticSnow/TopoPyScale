"""Run the base config with overrides: python run_one.py <name> '<json overrides>'."""
import json, sys
from TopoPyScale import topoclass as tc
name, over = sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
mp = tc.Topoclass('config.yml', overrides={'outputs.directory': f'outputs/{name}', **over})
mp.run()
