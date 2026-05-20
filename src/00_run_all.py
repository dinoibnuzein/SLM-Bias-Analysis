from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_step(command: list[str]) -> None:
    print("\n" + "=" * 80)
    print("RUN:", " ".join(command))
    print("=" * 80)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Jalankan seluruh pipeline: filtering -> eksperimen -> analisis.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--skip-filter", action="store_true", help="Lewati filtering jika filtered_opinions.csv sudah ada.")
    parser.add_argument("--mock", action="store_true", help="Tes pipeline tanpa menjalankan Ollama/model asli.")
    parser.add_argument("--force-rebuild-index", action="store_true", help="Bangun ulang index RAG IndoBERT.")
    args = parser.parse_args()

    src_dir = Path(__file__).resolve().parent
    py = sys.executable

    if not args.skip_filter:
        run_step([py, str(src_dir / "01_filter_dataset.py")])

    exp_cmd = [py, str(src_dir / "02_run_experiments.py"), "--config", args.config]
    if args.mock:
        exp_cmd.append("--mock")
    if args.force_rebuild_index:
        exp_cmd.append("--force-rebuild-index")
    run_step(exp_cmd)

    run_step([py, str(src_dir / "03_analyze_results.py"), "--config", args.config])

    print("\nSelesai. Cek hasil di folder outputs/.")


if __name__ == "__main__":
    main()
