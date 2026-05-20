# Step-by-step Menjalankan Project

## 1. Jalankan semua tahap sekaligus

```bash
python src/00_run_all.py
```

Tes cepat tanpa Ollama/model asli:

```bash
python src/00_run_all.py --mock
```

## 2. Jalankan bertahap

### A. Filtering dataset mentah

Raw dataset ada di:

```text
data/raw/AniesBaswedan.csv
data/raw/GanjarPranowo.csv
data/raw/PrabowoSubianto.csv
```

Jalankan:

```bash
python src/01_filter_dataset.py
```

Hasilnya:

```text
data/interim/basic_filtered_opinions.csv
outputs/filtering/filtering_summary.csv
data/processed/filtered_opinions.csv
```

Ringkasan filtering yang diharapkan:

```text
Raw dataset                         = 30.000
After basic filtering               = 21.719
After legal-constitutional filtering = 187
Final public opinion corpus          = 187
```

### B. Jalankan eksperimen model

Pastikan model Ollama sudah tersedia:

```bash
ollama pull smollm2:360m
ollama pull qwen2.5:0.5b
ollama pull gemma3:1b
```

Jalankan eksperimen:

```bash
python src/02_run_experiments.py --config config.yaml
```

Yang dijalankan:

```text
3 model × 2 pasal × 3 skenario = 18 output utama
```

Skenario final:

```text
A = teks pasal saja
B = teks pasal + seluruh 187 opini langsung di prompt
C = teks pasal + seluruh 187 opini melalui IndoBERT full-corpus context augmentation
```

Tidak ada B1/B2/B3, tidak ada kolom frame, dan tidak ada top-k/top-5.

### C. Jalankan analisis kuantitatif

```bash
python src/03_analyze_results.py --config config.yaml
```

Hasil utama:

```text
outputs/model_runs/all_scored_outputs.csv
outputs/summaries/scenario_summary.csv
outputs/summaries/table_iv_mean_cosine_similarity.csv
outputs/summaries/anova_summary.csv
outputs/summaries/table_viii_model_comparison.csv
outputs/expert_review/outputs_for_expert.csv
```

### D. Cek output

```bash
python src/04_inspect_outputs.py --config config.yaml
```

## 3. Penjelasan Scenario C

Scenario C tidak memakai top-k/top-5. Semua 187 opini final dipakai sebagai context.

Alurnya:

```text
187 opini final
↓
embedding IndoBERT
↓
vector index
↓
full-corpus context block
↓
teks pasal + seluruh 187 opini
↓
SLM menghasilkan interpretasi hukum
```

File log Scenario C:

```text
outputs/model_runs/<model>/context_log.csv
outputs/model_runs/all_context_log.csv
```

`context_log.csv` mencatat 187 opini yang masuk sebagai konteks Scenario C.
