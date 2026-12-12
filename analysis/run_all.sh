#!/usr/bin/env bash
# Reproduce every statistic, table and figure of the paper.
#   ./run_all.sh              -> uses the parsed logs in analysis/data (no raw logs needed)
#   ./run_all.sh /path/results -> first re-parses the raw result .txt files (folder with results3_*, results4_* ...)
#   RENDER=1 ./run_all.sh     -> also renders the PNG figures (needs playwright + chromium)
set -euo pipefail
cd "$(dirname "$0")"
if [ $# -ge 1 ]; then
  (cd data && python ../parse_results.py "$1" > /dev/null && python ../parse_fuzzy.py "$1" > /dev/null)
fi
cd data
python ../summarize.py  > /dev/null     # per-family statistics (summary.json)
python ../build_data.py > /dev/null     # data.json for tables and plots, reliability_runs.csv
python ../stats_tests.py > /dev/null    # hypothesis tests -> stats.json, paper/tables_stats.tex
python ../gen_tables.py > /dev/null     # paper/tables_auto.tex
cd ..
python make_plots_html.py               # paper/plots.html and docs/index.html
if [ "${RENDER:-0}" = "1" ]; then python render_figures.py; fi
echo "analysis finished"
