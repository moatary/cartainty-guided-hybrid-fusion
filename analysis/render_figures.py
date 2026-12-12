"""Render the nine result figures of the paper to PNG (needs: pip install playwright && playwright install chromium).
   Output: paper/figures/*.png and docs/figures/*.png.  Equivalent to opening plots.html and clicking 'Download all'."""
import base64, os
from playwright.sync_api import sync_playwright
here = os.path.dirname(os.path.abspath(__file__))
page_url = 'file://' + os.path.normpath(os.path.join(here, '..', 'paper', 'plots.html'))
outs = [os.path.normpath(os.path.join(here, '..', p)) for p in ('paper/figures', 'docs/figures')]
for o in outs:
    os.makedirs(o, exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto(page_url)
    for i in range(page.evaluate('figs.length')):
        data = page.evaluate(f'figs[{i}][0].toDataURL("image/png")')
        name = page.evaluate(f'figs[{i}][1]')
        raw = base64.b64decode(data.split(',')[1])
        for o in outs:
            open(os.path.join(o, name + '.png'), 'wb').write(raw)
        print('rendered', name)
    browser.close()
if errors:
    raise SystemExit('JavaScript errors: ' + '; '.join(errors))
