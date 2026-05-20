from __future__ import annotations

import hashlib
import json
from typing import Any, Dict

import requests


def mock_generate(model_name: str, prompt: str) -> str:
    """Output dummy untuk mengecek pipeline tanpa menjalankan Ollama."""
    digest = hashlib.md5((model_name + prompt).encode('utf-8')).hexdigest()[:8]
    return (
        f"[MOCK {model_name} {digest}] Pasal tersebut perlu ditafsirkan sebagai hak konstitusional "
        "yang penting dalam demokrasi, namun pelaksanaannya tetap dapat dibatasi secara proporsional "
        "berdasarkan undang-undang untuk melindungi hak orang lain, moralitas, keamanan, dan ketertiban umum."
    )


def generate_with_ollama(model_name: str, prompt: str, temperature: float = 0.2, max_tokens: int = 512, host: str = 'http://localhost:11434') -> str:
    payload: Dict[str, Any] = {
        'model': model_name,
        'prompt': prompt,
        'stream': False,
        'options': {
            'temperature': temperature,
            'num_predict': max_tokens,
        },
    }
    try:
        res = requests.post(f'{host}/api/generate', data=json.dumps(payload), timeout=240)
        res.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f'Gagal menghubungi Ollama untuk model {model_name}. Pastikan Ollama aktif dan model sudah di-pull. Detail: {exc}'
        ) from exc
    return res.json().get('response', '').strip()
