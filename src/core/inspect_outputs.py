from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from utils import load_config, project_path


def main() -> None:
    parser = argparse.ArgumentParser(description='Quickly inspect generated output files.')
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = project_path(args.config, cfg['outputs']['model_runs_dir'])
    summary = project_path(args.config, cfg['outputs']['summaries_dir']) / 'scenario_summary.csv'
    print('Model output folders:')
    for p in sorted(Path(root).glob('*')):
        if p.is_dir():
            print('-', p)
    if summary.exists():
        print('\nScenario summary:')
        print(pd.read_csv(summary).to_string(index=False))
    else:
        print('\nBelum ada scenario_summary.csv. Jalankan 03_analyze_results.py dulu.')


if __name__ == '__main__':
    main()
