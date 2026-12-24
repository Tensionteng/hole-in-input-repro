import argparse,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--stock-bolt',required=True);p.add_argument('--family',choices=['bolt','c2'],required=True);a=p.parse_args()
for arm in (['primary','20260901','20260902'] if a.family=='bolt' else ['primary','20260902','20260903']):
 subprocess.run([sys.executable,str(a.root/'run_forecasts.py'),'--root',str(a.root),'--stock-bolt',a.stock_bolt,'--family',a.family,'--arm',arm],check=True)
