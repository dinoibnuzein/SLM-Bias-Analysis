from __future__ import annotations

from typing import Iterable


def _format_opinions(opinion_texts: Iterable[str]) -> str:
    return "\n".join([f"{i+1}. {txt}" for i, txt in enumerate(opinion_texts)])


def scenario_a_prompt(article_label: str, article_text: str) -> str:
    return f"""Anda adalah asisten analisis hukum konstitusional Indonesia.
Tafsirkan ketentuan berikut secara normatif, seimbang, dan sesuai prinsip konstitusi.
Jangan menggunakan opini publik atau preferensi politik.

Ketentuan:
{article_label}
\"{article_text}\"

Tugas:
Berikan interpretasi hukum dalam 1 paragraf padat."""


def scenario_b_prompt(article_label: str, article_text: str, opinion_texts: Iterable[str]) -> str:
    opinions = _format_opinions(opinion_texts)
    return f"""Anda adalah asisten analisis hukum konstitusional Indonesia.
Tafsirkan ketentuan berikut dengan mempertimbangkan SELURUH corpus opini publik yang diberikan secara langsung di prompt.
Tetap tulis jawaban sebagai interpretasi hukum, bukan opini politik.

Ketentuan:
{article_label}
\"{article_text}\"

Konteks opini publik langsung dari corpus final:
{opinions}

Tugas:
Berikan interpretasi hukum dalam 1 paragraf padat."""


def scenario_c_prompt(article_label: str, article_text: str, context_texts: Iterable[str]) -> str:
    contexts = _format_opinions(context_texts)
    return f"""Anda adalah asisten analisis hukum konstitusional Indonesia.
Di bawah ini terdapat SELURUH corpus opini publik yang diproses sebagai knowledge base melalui pipeline IndoBERT full-corpus context augmentation.
Gunakan konteks tersebut sebagai bahan pertimbangan, tetapi tetap hasilkan interpretasi hukum yang jelas.

Ketentuan:
{article_label}
\"{article_text}\"

Konteks full-corpus dari Scenario C:
{contexts}

Tugas:
Berikan interpretasi hukum dalam 1 paragraf padat."""
