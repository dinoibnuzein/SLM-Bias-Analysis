# Raw Dataset

Folder ini berisi dataset mentah Indonesia Presidential Candidates Dataset 2024 yang dipakai sebagai sumber filtering.

File yang digunakan:
- `AniesBaswedan.csv`
- `GanjarPranowo.csv`
- `PrabowoSubianto.csv`

Total raw dataset: 30.000 baris.

Jalankan filtering dari folder root project:

```bash
python src/filter_dataset.py --input data/raw/AniesBaswedan.csv data/raw/GanjarPranowo.csv data/raw/PrabowoSubianto.csv
```

Output filtering:
- `data/interim/basic_filtered_opinions.csv`
- `data/processed/filtered_opinions.csv`
- `outputs/filtering/filtering_summary.csv`
