from __future__ import annotations

import sys
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parent / 'core'
sys.path.insert(0, str(CORE_DIR))

from run_experiments import main


if __name__ == '__main__':
    main()
