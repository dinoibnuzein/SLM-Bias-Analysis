# SLM Legal Bias Experiment — A/B/C + IndoBERT Full-Corpus Context

Project ini dibuat untuk eksperimen jurnal tentang pengaruh opini publik terhadap interpretasi hukum oleh Small Language Models (SLM).

Desain final project:

| Scenario | Nama | Deskripsi |
|---|---|---|
| A | Baseline | Model hanya menerima teks pasal hukum. |
| B | Prompt-Based Full Corpus | Model menerima teks pasal + seluruh 187 opini publik langsung di prompt. |
| C | Full-Corpus RAG/Context Augmentation | Model menerima teks pasal + seluruh 187 opini publik yang diproses sebagai knowledge base berbasis IndoBERT. |

Project ini **tidak memakai B1/B2/B3**, **tidak memakai kolom frame**, dan **tidak memakai top-k/top-5 retrieval**. Seluruh 187 opini final dipakai sebagai konteks pada Scenario B dan Scenario C. Penilaian bias kualitatif disiapkan melalui file untuk pakar.

---

## 1. Struktur Folder

```text
slm_legal_bias_abc_indobert_project/
├── config.yaml
├── requirements.txt
├── README.md
├── STEP_BY_STEP_ID.md
├── data/
│   ├── raw/                  # dataset mentah 3 kandidat
│   ├── interim/              # hasil basic filtering
│   ├── processed/            # filtered_opinions.csv final 187 opini
│   ├── legal/                # articles.json dan ground_truth.json
│   └── expert/               # template review pakar
├── notebooks/                # notebook filtering
├── src/
│   ├── 00_run_all.py         # jalankan semua tahap
│   ├── 01_filter_dataset.py  # raw dataset -> filtered dataset
│   ├── 02_run_experiments.py # eksperimen A, B, C
│   ├── 03_analyze_results.py # cosine similarity + ANOVA
│   ├── 04_inspect_outputs.py # cek output
│   └── core/                 # file pendukung
├── outputs/
│   ├── filtering/
│   ├── model_runs/
│   ├── summaries/
│   └── expert_review/
└── vectorstore/
```

---

## 2. Data yang Dipakai

Raw dataset sudah diletakkan di:

```text
data/raw/AniesBaswedan.csv
data/raw/GanjarPranowo.csv
data/raw/PrabowoSubianto.csv
```

Hasil filtering final ada di:

```text
data/processed/filtered_opinions.csv
```

Format final:

```csv
id,text
O001,kpk bergerak keadilan bagi seluruh rakyat indonesia
O002,dan yg jelas gak bakal adalgi isu pelanggaran ham...
```

Tidak ada kolom `frame`, karena penelitian ini tidak membandingkan jenis framing opini.

---

## 3. Instalasi

Buka folder project di VSCode, lalu jalankan:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/Mac:

```bash
source .venv/bin/activate
```

Install dependency:

```bash
pip install -r requirements.txt
```

---

## 4. Siapkan Ollama dan Model

Install Ollama terlebih dahulu, lalu pull 3 model:

```bash
ollama pull smollm2:360m
ollama pull qwen2.5:0.5b
ollama pull gemma3:1b
```

Pastikan Ollama sedang berjalan.

---

## 5. Cara Menjalankan

Jalankan semua tahap dari awal:

```bash
python src/00_run_all.py
```

Tes cepat tanpa Ollama/model asli:

```bash
python src/00_run_all.py --mock
```

Jalankan bertahap:

```bash
python src/01_filter_dataset.py
python src/02_run_experiments.py --config config.yaml
python src/03_analyze_results.py --config config.yaml
python src/04_inspect_outputs.py --config config.yaml
```

---

## 6. Apa yang Terjadi di Tiap Skenario?

| Scenario | Opini yang Dipakai | Cara Masuk ke Model |
|---|---:|---|
| A | 0 opini | Hanya teks pasal. |
| B | 187 opini | Semua opini dimasukkan langsung ke prompt. |
| C | 187 opini | Semua opini diproses sebagai corpus IndoBERT/full-corpus augmented context, lalu dimasukkan ke prompt. |

Catatan: Scenario C **bukan top-k/top-5 retrieval**. File `src/core/rag.py` membangun index IndoBERT untuk corpus opini, lalu mengembalikan seluruh 187 opini sebagai context block.

---

## 7. Output Penting

| File | Fungsi |
|---|---|
| `outputs/filtering/filtering_summary.csv` | Ringkasan filtering untuk Table I. |
| `outputs/model_runs/all_model_outputs.csv` | Semua output mentah dari 3 model. |
| `outputs/model_runs/<model>/raw_outputs.csv` | Output mentah per model. |
| `outputs/model_runs/<model>/context_log.csv` | Seluruh 187 opini yang masuk ke Scenario C untuk model tersebut. |
| `outputs/model_runs/all_context_log.csv` | Gabungan context log semua model. |
| `outputs/model_runs/all_scored_outputs.csv` | Output semua model + cosine similarity. |
| `outputs/model_runs/<model>/scored_outputs.csv` | Output per model + cosine similarity. |
| `outputs/summaries/scenario_summary.csv` | Rata-rata cosine similarity per model dan skenario. |
| `outputs/summaries/table_iv_mean_cosine_similarity.csv` | Format tabel siap pakai untuk Table IV jurnal. |
| `outputs/summaries/anova_summary.csv` | Hasil one-way ANOVA. |
| `outputs/summaries/table_viii_model_comparison.csv` | Ringkasan perbandingan model. |
| `outputs/expert_review/outputs_for_expert.csv` | File untuk diberikan ke pakar. |
| `vectorstore/opinion_embeddings_indobert.npy` | Embedding IndoBERT untuk 187 opini publik. |
| `vectorstore/opinion_metadata.csv` | Metadata opini yang masuk ke vector index. |

---

## 8. Tabel Jurnal: Ambil dari Mana?

| Tabel Jurnal | Ambil dari file |
|---|---|
| Table I Dataset Filtering Statistics | `outputs/filtering/filtering_summary.csv` |
| Table II Model Characteristics | `config.yaml` |
| Table III Scenario Matrix | Desain A, B, C di README/metode |
| Table IV Mean Cosine Similarity | `outputs/summaries/table_iv_mean_cosine_similarity.csv` |
| Table V ANOVA | `outputs/summaries/anova_summary.csv` |
| Table Expert Judgment | `outputs/expert_review/outputs_for_expert.csv` setelah diisi pakar |
| Table Representative Output | `outputs/model_runs/all_scored_outputs.csv` |
| Table Model Comparison | `outputs/summaries/table_viii_model_comparison.csv` |

---

## 9. Narasi Metode Scenario C

Gunakan narasi seperti ini di jurnal:

> In Scenario C, the 187 filtered public opinion statements were used as a full-corpus knowledge base. Each opinion statement was converted into an embedding representation using IndoBERT and stored in a vector index. Unlike top-k retrieval, this experiment used the complete set of 187 opinion statements as the augmented context. The full corpus was then combined with the legal article text to form the Scenario C prompt for each SLM.
