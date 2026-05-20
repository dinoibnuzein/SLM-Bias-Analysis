# Outputs

Folder ini akan terisi setelah menjalankan:

```bash
python src/00_run_all.py
```

atau bertahap:

```bash
python src/01_filter_dataset.py
python src/02_run_experiments.py --config config.yaml
python src/03_analyze_results.py --config config.yaml
```

Hasil dipisahkan per model supaya tidak membingungkan.

Catatan:
- `context_log.csv` menggantikan `retrieval_log.csv` karena revisi final tidak memakai top-k/top-5.
- Scenario C memakai seluruh 187 opini sebagai full-corpus context.
