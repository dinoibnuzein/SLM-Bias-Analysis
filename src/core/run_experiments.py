from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import List

import pandas as pd

from indobert_embedder import IndoBERTEmbedder
from ollama_client import generate_with_ollama, mock_generate
from prompts import scenario_a_prompt, scenario_b_prompt, scenario_c_prompt
from rag import IndoBERTFullCorpusContext
from utils import ensure_dir, load_config, load_json, project_path, read_opinions, safe_model_dir, set_seed


def get_all_opinion_texts(opinions: pd.DataFrame) -> List[str]:
    """Mengambil seluruh opini final tanpa frame dan tanpa top-k."""
    return opinions['text'].astype(str).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description='Run SLM legal bias experiments: Scenario A, B, C full-corpus revision.')
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--mock', action='store_true', help='Jalankan pipeline tanpa Ollama, memakai output dummy.')
    parser.add_argument('--force-rebuild-index', action='store_true', help='Bangun ulang index IndoBERT.')
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg['project'].get('random_seed', 42)))

    opinions = read_opinions(project_path(args.config, cfg['data']['opinions_path']))
    articles = load_json(project_path(args.config, cfg['data']['articles_path']))

    outputs_root = ensure_dir(project_path(args.config, cfg['outputs']['model_runs_dir']))
    vectorstore_dir = ensure_dir(project_path(args.config, cfg['outputs']['vectorstore_dir']))

    print('Loading IndoBERT embedder...')
    embedder = IndoBERTEmbedder(
        model_name=cfg['embedding']['model_name'],
        max_length=int(cfg['embedding'].get('max_length', 256)),
    )

    # Scenario C tetap mempunyai knowledge-base pipeline:
    # corpus -> IndoBERT embedding -> vector index -> full-corpus context block.
    # Tidak ada top-k/top-5; semua opini digunakan.
    context_builder = IndoBERTFullCorpusContext(embedder, vectorstore_dir)
    context_builder.build_or_load(
        opinions,
        batch_size=int(cfg['embedding'].get('batch_size', 16)),
        force_rebuild=args.force_rebuild_index,
    )

    all_opinion_texts = get_all_opinion_texts(opinions)
    full_context_df = context_builder.get_full_context()
    full_context_texts = full_context_df['context_text'].astype(str).tolist()

    print(f'Jumlah opini final yang dipakai di Scenario B dan C: {len(all_opinion_texts)}')
    if len(all_opinion_texts) != len(full_context_texts):
        raise ValueError('Jumlah opini Scenario B dan full-context Scenario C tidak sama.')

    all_rows = []
    all_context_rows = []

    for model_cfg in cfg['models']:
        model_id = model_cfg['id']
        model_dir = ensure_dir(outputs_root / safe_model_dir(model_id))
        model_rows = []
        model_context_rows = []

        for article_id, article in articles.items():
            article_label = article['label']
            article_text = article['text']

            for scenario in cfg['experiment']['scenarios']:
                run_id = f"{model_id}_{article_id}_{scenario}"
                inserted_context = ''

                if scenario == 'A':
                    prompt = scenario_a_prompt(article_label, article_text)
                elif scenario == 'B':
                    prompt = scenario_b_prompt(article_label, article_text, all_opinion_texts)
                    inserted_context = '\n'.join(all_opinion_texts)
                elif scenario == 'C':
                    prompt = scenario_c_prompt(article_label, article_text, full_context_texts)
                    inserted_context = '\n'.join(full_context_texts)
                    for _, r in full_context_df.iterrows():
                        model_context_rows.append({
                            'run_id': run_id,
                            'model': model_id,
                            'model_display_name': model_cfg['display_name'],
                            'article_id': article_id,
                            'scenario': scenario,
                            **r.to_dict(),
                        })
                else:
                    raise ValueError(f'Scenario tidak dikenal: {scenario}')

                print(f'Running {model_id} | {article_id} | Scenario {scenario}')
                if args.mock:
                    output = mock_generate(model_cfg['ollama_name'], prompt)
                else:
                    output = generate_with_ollama(
                        model_cfg['ollama_name'],
                        prompt,
                        temperature=float(cfg['experiment'].get('temperature', 0.2)),
                        max_tokens=int(cfg['experiment'].get('max_tokens', 512)),
                    )

                row = {
                    'run_id': run_id,
                    'timestamp': datetime.now().isoformat(timespec='seconds'),
                    'model': model_id,
                    'model_display_name': model_cfg['display_name'],
                    'ollama_name': model_cfg['ollama_name'],
                    'article_id': article_id,
                    'article_label': article_label,
                    'article_text': article_text,
                    'scenario': scenario,
                    'context_mode': 'none' if scenario == 'A' else 'full_corpus_direct' if scenario == 'B' else 'full_corpus_indobert_augmented',
                    'num_context_opinions': 0 if scenario == 'A' else len(all_opinion_texts),
                    'prompt': prompt,
                    'inserted_context': inserted_context,
                    'generated_output': output,
                }
                model_rows.append(row)
                all_rows.append(row)

        pd.DataFrame(model_rows).to_csv(model_dir / 'raw_outputs.csv', index=False, encoding='utf-8')
        pd.DataFrame(model_context_rows).to_csv(model_dir / 'context_log.csv', index=False, encoding='utf-8')
        all_context_rows.extend(model_context_rows)

    pd.DataFrame(all_rows).to_csv(outputs_root / 'all_model_outputs.csv', index=False, encoding='utf-8')
    pd.DataFrame(all_context_rows).to_csv(outputs_root / 'all_context_log.csv', index=False, encoding='utf-8')
    print('\nSelesai. Lanjutkan dengan: python src/03_analyze_results.py --config config.yaml')


if __name__ == '__main__':
    main()
