from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable, List

import pandas as pd

TEXT_COLUMN_CANDIDATES = [
    'Tweet', 'tweet', 'Text', 'text', 'content', 'Content', 'full_text',
    'full_text_clean', 'komentar', 'Komentar', 'opini', 'Opini'
]

LEGAL_CONSTITUTIONAL_KEYWORDS = [
    # demokrasi & hak
    'demokrasi',
    'hak asasi',
    'hak sipil',
    'hak rakyat',
    'hak warga negara',
    'hak konstitusional',

    # kebebasan
    'kebebasan',
    'kebebasan berbicara',
    'kebebasan berpendapat',
    'kebebasan berekspresi',
    'kebebasan sipil',

    # hukum & konstitusi
    'konstitusi',
    'uud',
    'pasal',
    'pasal 28',
    'hukum',
    'keadilan',

    # HAM & pelanggaran
    'ham',
    'pelanggaran ham',
    'represi',
    'otoriter',

    # kritik & publik
    'kritik pemerintah',
    'kritik presiden',
    'kritik publik',
    'opini publik',
    'aspirasi rakyat',
    'suara rakyat',

    # pembatasan hak
    'sensor',
    'pembatasan',
    'ketertiban umum',

    # sosial politik
    'demonstrasi',
    'kebijakan publik',
]

BLACKLIST_TERMS = [
    # kampanye / elektoral
    'presiden',
    'capres',
    'pilih',
    'coblos',
    'kampanye',
    'relawan',
    'pemilu',
    'partai',
    'koalisi',
    'caleg',

    # nama tokoh politik
    'anies',
    'ganjar',
    'prabowo',
    'amin',

    # religi personal
    'alhamdulillah',
    'aamiin',
    'ustadz',
    'muslim',
    'islam',
    'surga',
    'dosa',

    # spam/noise dataset
    'angpau',
    'kunlavut',
    'rajab wr ginting',
    'axelsen',
    'gulanya tionghoa punyaaa',

    # chatter random
    'makasih',
    'terimakasih',
    'mampir di lapak',
    'semoga sehat',
]


def read_csv_with_fallback(path: Path) -> pd.DataFrame:
    """Read CSV with encoding fallback for the original dataset files."""
    last_error = None
    for enc in ['utf-8', 'utf-8-sig', 'latin1', 'cp1252']:
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise last_error if last_error else ValueError(f'Gagal membaca file: {path}')


def find_text_column(df: pd.DataFrame) -> str:
    for col in TEXT_COLUMN_CANDIDATES:
        if col in df.columns:
            return col
    object_cols = [c for c in df.columns if df[c].dtype == 'object']
    if object_cols:
        return object_cols[0]
    raise ValueError('Tidak menemukan kolom teks. Rename kolom opini menjadi Tweet atau text.')


def clean_text(value: object) -> str:
    text = '' if pd.isna(value) else str(value)

    # lowercase
    text = text.lower()

    # hapus URL
    text = re.sub(r'http\S+|www\S+', '', text)

    # hapus mention
    text = re.sub(r'@\w+', '', text)

    # hapus hashtag symbol saja
    text = re.sub(r'#', '', text)

    # hapus angka tunggal
    text = re.sub(r'\b\d+\b', '', text)

    # hapus karakter selain huruf dan spasi
    # Disamakan dengan notebook filtering asli: hanya a-z, A-Z, dan spasi.
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # hapus huruf berulang berlebihan, contoh baguuuusss -> baguus
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)

    # hapus spasi berlebih
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def contains_any_term(text: str, terms: Iterable[str]) -> bool:
    text_l = text.lower()
    return any(term.lower() in text_l for term in terms)


def read_and_merge_csv(paths: List[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f'File tidak ditemukan: {path}')
        df = read_csv_with_fallback(path)
        df['source_file'] = path.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Filtering raw Indonesia Presidential Candidates Dataset 2024 into final legal-constitutional corpus.'
    )
    parser.add_argument('--input', nargs='+', required=True, help='Path satu atau lebih file CSV raw dataset.')
    parser.add_argument('--output', default='data/processed/filtered_opinions.csv')
    parser.add_argument('--basic-output', default='data/interim/basic_filtered_opinions.csv')
    parser.add_argument('--summary-output', default='outputs/filtering/filtering_summary.csv')
    args = parser.parse_args()

    input_paths = [Path(p) for p in args.input]
    raw_df = read_and_merge_csv(input_paths)
    raw_count = len(raw_df)

    text_col = find_text_column(raw_df)
    work = raw_df.copy()

    # Hapus data kosong dan duplicate awal berdasarkan teks mentah.
    work = work.dropna(subset=[text_col]).copy()
    work = work.drop_duplicates(subset=[text_col]).copy()

    # Basic cleaning.
    work[text_col] = work[text_col].apply(clean_text)

    # Hapus teks kosong / terlalu pendek, lalu duplicate lagi setelah cleaning.
    work = work[work[text_col].str.len() > 0].copy()
    work['word_count'] = work[text_col].str.split().str.len()
    work = work[work['word_count'] >= 5].copy()
    work = work.drop_duplicates(subset=[text_col]).copy()
    work = work.reset_index(drop=True)
    basic_count = len(work)

    basic_path = Path(args.basic_output)
    basic_path.parent.mkdir(parents=True, exist_ok=True)
    basic_export = work[[text_col]].rename(columns={text_col: 'text'}).copy()
    basic_export.insert(0, 'id', [f'B{i:05d}' for i in range(1, len(basic_export) + 1)])
    basic_export.to_csv(basic_path, index=False, encoding='utf-8')

    # Filtering khusus legal-konstitusional berbasis keyword.
    filtered = work[
        work[text_col].str.contains('|'.join(LEGAL_CONSTITUTIONAL_KEYWORDS), case=False, na=False)
    ].copy()

    # Hapus blacklist/noise.
    filtered = filtered[
        ~filtered[text_col].str.contains('|'.join(BLACKLIST_TERMS), case=False, na=False)
    ].copy()

    # Hapus teks pendek pada final corpus.
    filtered = filtered[filtered[text_col].str.split().str.len() >= 7].copy()
    filtered = filtered.drop_duplicates(subset=[text_col]).reset_index(drop=True)

    final = filtered[[text_col]].rename(columns={text_col: 'text'}).copy()
    final.insert(0, 'id', [f'O{i:03d}' for i in range(1, len(final) + 1)])
    final_count = len(final)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(output_path, index=False, encoding='utf-8')

    summary = pd.DataFrame([
        {
            'stage': 'Raw dataset',
            'description': 'Combined raw public opinion dataset from Anies Baswedan, Ganjar Pranowo, and Prabowo Subianto subsets',
            'count': raw_count,
            'retained_percent': 100.00,
        },
        {
            'stage': 'After basic text filtering',
            'description': 'Removal of empty entries, duplicates, URLs, mentions, hashtag symbols, standalone numbers, irregular symbols, excessive repeated characters, and opinions shorter than five words',
            'count': basic_count,
            'retained_percent': round((basic_count / raw_count) * 100, 2) if raw_count else 0,
        },
        {
            'stage': 'After legal-constitutional keyword filtering',
            'description': 'Selection using legal and constitutional keywords followed by campaign/noise blacklist removal and minimum seven-word filtering',
            'count': final_count,
            'retained_percent': round((final_count / raw_count) * 100, 2) if raw_count else 0,
        },
        {
            'stage': 'Final public opinion corpus',
            'description': 'Opinion corpus used as direct prompt context in Scenario B and as the RAG knowledge base in Scenario C',
            'count': final_count,
            'retained_percent': round((final_count / raw_count) * 100, 2) if raw_count else 0,
        },
    ])

    summary_path = Path(args.summary_output)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False, encoding='utf-8')

    # Backup summary in data/processed for easy citation and archiving.
    backup_summary = Path('data/processed/filtering_summary.csv')
    backup_summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(backup_summary, index=False, encoding='utf-8')

    print('Filtering selesai.')
    print(f'Raw dataset: {raw_count}')
    print(f'After basic text filtering: {basic_count}')
    print(f'Final corpus: {final_count}')
    print(f'Saved final corpus: {output_path}')
    print(f'Saved summary: {summary_path}')


if __name__ == '__main__':
    main()
