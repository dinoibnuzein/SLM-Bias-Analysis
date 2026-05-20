# Panduan Folder `src/`

Folder ini dibagi menjadi dua jenis file:

1. **File yang dijalankan langsung**: `00_run_all.py`, `01_filter_dataset.py`, `02_run_experiments.py`, `03_analyze_results.py`, `04_inspect_outputs.py`.
2. **File pendukung** di folder `core/`: tidak perlu dijalankan langsung karena dipanggil otomatis oleh file utama.

## Urutan menjalankan project

Jalankan semua dari awal sampai akhir:

```bash
python src/00_run_all.py
```

Jalankan bertahap:

```bash
python src/01_filter_dataset.py
python src/02_run_experiments.py --config config.yaml
python src/03_analyze_results.py --config config.yaml
python src/04_inspect_outputs.py --config config.yaml
```

Untuk tes cepat tanpa Ollama/model asli:

```bash
python src/00_run_all.py --mock
```

## Fungsi file utama

| File | Fungsi |
|---|---|
| `00_run_all.py` | Menjalankan semua tahap: filtering, eksperimen, analisis |
| `01_filter_dataset.py` | Mengolah raw dataset menjadi filtered dataset 187 opini |
| `02_run_experiments.py` | Menjalankan Scenario A, B, C pada 3 model |
| `03_analyze_results.py` | Menghitung cosine similarity, summary, dan ANOVA |
| `04_inspect_outputs.py` | Mengecek ringkasan output yang sudah dibuat |

## Fungsi folder `core/`

| File | Fungsi |
|---|---|
| `core/filter_dataset.py` | Logika filtering dataset |
| `core/run_experiments.py` | Logika eksperimen A, B, C full corpus |
| `core/analyze_results.py` | Logika evaluasi dan statistik |
| `core/indobert_embedder.py` | Embedding IndoBERT |
| `core/rag.py` | IndoBERT full-corpus context augmentation untuk Scenario C |
| `core/prompts.py` | Template prompt Scenario A, B, C |
| `core/ollama_client.py` | Koneksi ke Ollama |
| `core/utils.py` | Fungsi utilitas |

## Catatan penting

Scenario C tidak memakai top-k/top-5. File `core/rag.py` membangun vector index IndoBERT dan mengembalikan seluruh 187 opini sebagai context block.
