from __future__ import annotations

import sys
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parent / 'core'
sys.path.insert(0, str(CORE_DIR))

from filter_dataset import main as filter_main


def main() -> None:
    # Kalau tidak diberi argumen, otomatis memakai 3 raw dataset yang ada di data/raw.
    if len(sys.argv) == 1:
        project_root = Path(__file__).resolve().parents[1]
        sys.argv.extend([
            '--input',
            str(project_root / 'data/raw/AniesBaswedan.csv'),
            str(project_root / 'data/raw/GanjarPranowo.csv'),
            str(project_root / 'data/raw/PrabowoSubianto.csv'),
        ])
    filter_main()


if __name__ == '__main__':
    main()
