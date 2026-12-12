"""Embed analysis/data/data.json into plots_template.html and write
   paper/plots.html (offline page to download the PNGs) and docs/index.html (GitHub Pages site)."""
import json, os, shutil
here = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(here, 'data', 'data.json')))
P = dict(gain=d['summary']['gain'], gain_sd=d['summary']['gain_sd'], budget=d['budget'], raw=d['raw'], scatter=d['scatter'],
         perclass=d['perclass'], fuzzy_ablation=d['fuzzy_ablation'], nbins=d['nbins'], reliability=d['reliability'])
html = open(os.path.join(here, 'plots_template.html')).read().replace('__DATA__', json.dumps(P))
for out in ('../paper/plots.html', '../docs/index.html'):
    path = os.path.join(here, out)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'w').write(html)
    print('wrote', os.path.normpath(path))
