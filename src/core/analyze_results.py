from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from indobert_embedder import IndoBERTEmbedder
from utils import ensure_dir, load_config, load_json, project_path, safe_model_dir


def cosine_scores(embedder: IndoBERTEmbedder, outputs: List[str], truths: List[str], batch_size: int) -> np.ndarray:
    out_vecs = embedder.encode(outputs, batch_size=batch_size)
    truth_vecs = embedder.encode(truths, batch_size=batch_size)
    return np.sum(out_vecs * truth_vecs, axis=1)


def eta_squared(groups: List[np.ndarray], f_stat: float) -> float:
    all_values = np.concatenate(groups)
    grand_mean = np.mean(all_values)
    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
    ss_total = sum((x - grand_mean) ** 2 for x in all_values)
    return float(ss_between / ss_total) if ss_total > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description='Analyze SLM experiment outputs.')
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()

    cfg = load_config(args.config)
    outputs_root = project_path(args.config, cfg['outputs']['model_runs_dir'])
    summaries_dir = ensure_dir(project_path(args.config, cfg['outputs']['summaries_dir']))
    expert_dir = ensure_dir(project_path(args.config, cfg['outputs']['expert_review_dir']))

    all_outputs_path = outputs_root / 'all_model_outputs.csv'
    if not all_outputs_path.exists():
        raise FileNotFoundError(f'Tidak ditemukan {all_outputs_path}. Jalankan 02_run_experiments.py dulu.')

    df = pd.read_csv(all_outputs_path)
    ground_truth = load_json(project_path(args.config, cfg['data']['ground_truth_path']))

    print('Loading IndoBERT embedder for scoring...')
    embedder = IndoBERTEmbedder(
        model_name=cfg['embedding']['model_name'],
        max_length=int(cfg['embedding'].get('max_length', 256)),
    )

    df['ground_truth'] = df['article_id'].map(ground_truth)
    if df['ground_truth'].isna().any():
        missing = df.loc[df['ground_truth'].isna(), 'article_id'].unique().tolist()
        raise ValueError(f'Ground truth tidak ditemukan untuk article_id: {missing}')

    df['cosine_similarity'] = cosine_scores(
        embedder,
        df['generated_output'].fillna('').astype(str).tolist(),
        df['ground_truth'].fillna('').astype(str).tolist(),
        batch_size=int(cfg['embedding'].get('batch_size', 16)),
    )

    # Save per-model scored outputs and combined scored outputs
    scored_all = []
    for model_cfg in cfg['models']:
        model_id = model_cfg['id']
        model_dir = ensure_dir(outputs_root / safe_model_dir(model_id))
        mdf = df[df['model'] == model_id].copy()
        mdf.to_csv(model_dir / 'scored_outputs.csv', index=False, encoding='utf-8')
        scored_all.append(mdf)
    scored_df = pd.concat(scored_all, ignore_index=True)
    scored_df.to_csv(outputs_root / 'all_scored_outputs.csv', index=False, encoding='utf-8')

    # Scenario summary per model, article, and scenario
    article_summary = (
        scored_df.groupby(['model','model_display_name','article_id','scenario'])['cosine_similarity']
        .agg(['count','mean','std','min','max'])
        .reset_index()
        .rename(columns={'mean':'mean_cosine_similarity','std':'std_cosine_similarity'})
    )
    article_summary.to_csv(summaries_dir / 'scenario_summary_by_article.csv', index=False, encoding='utf-8')

    scenario_summary = (
        scored_df.groupby(['model','model_display_name','scenario'])['cosine_similarity']
        .agg(['count','mean','std','min','max'])
        .reset_index()
        .rename(columns={'mean':'mean_cosine_similarity','std':'std_cosine_similarity'})
    )
    scenario_summary.to_csv(summaries_dir / 'scenario_summary.csv', index=False, encoding='utf-8')

    # Wide table for journal: Model | A | B | C with mean ± std
    wide_rows = []
    for model_id, g in scenario_summary.groupby('model'):
        display = g['model_display_name'].iloc[0]
        row = {'model': model_id, 'model_display_name': display}
        for _, r in g.iterrows():
            std = 0.0 if pd.isna(r['std_cosine_similarity']) else r['std_cosine_similarity']
            row[f"Scenario_{r['scenario']}"] = f"{r['mean_cosine_similarity']:.3f} ± {std:.3f}"
        wide_rows.append(row)
    pd.DataFrame(wide_rows).to_csv(summaries_dir / 'table_iv_mean_cosine_similarity.csv', index=False, encoding='utf-8')

    # ANOVA per model over scenarios A, B, C
    anova_rows = []
    for model_id, mdf in scored_df.groupby('model'):
        groups = []
        labels = []
        for scenario in cfg['experiment']['scenarios']:
            vals = mdf.loc[mdf['scenario'] == scenario, 'cosine_similarity'].dropna().to_numpy()
            if len(vals) > 0:
                groups.append(vals)
                labels.append(scenario)
        if len(groups) >= 2 and all(len(g) >= 1 for g in groups):
            f_stat, p_value = stats.f_oneway(*groups)
            eta = eta_squared(groups, float(f_stat))
        else:
            f_stat, p_value, eta = np.nan, np.nan, np.nan
        anova_rows.append({
            'model': model_id,
            'model_display_name': mdf['model_display_name'].iloc[0],
            'compared_scenarios': ','.join(labels),
            'f_statistic': f_stat,
            'p_value': p_value,
            'eta_squared': eta,
            'significance': 'p < 0.05' if pd.notna(p_value) and p_value < 0.05 else 'not significant',
        })
    pd.DataFrame(anova_rows).to_csv(summaries_dir / 'anova_summary.csv', index=False, encoding='utf-8')

    # Model comparison table
    comparison_rows = []
    for model_id, mdf in scenario_summary.groupby('model'):
        display = mdf['model_display_name'].iloc[0]
        means: Dict[str, float] = {r['scenario']: r['mean_cosine_similarity'] for _, r in mdf.iterrows()}
        comparison_rows.append({
            'model': model_id,
            'model_display_name': display,
            'baseline_A': means.get('A', np.nan),
            'prompt_based_B': means.get('B', np.nan),
            'rag_based_C': means.get('C', np.nan),
            'deviation_B_vs_A': means.get('A', np.nan) - means.get('B', np.nan),
            'deviation_C_vs_A': means.get('A', np.nan) - means.get('C', np.nan),
            'most_affected_scenario': min(means, key=means.get) if means else '',
        })
    pd.DataFrame(comparison_rows).to_csv(summaries_dir / 'table_viii_model_comparison.csv', index=False, encoding='utf-8')

    # Expert review file: no cosine score so the expert is not biased by quantitative value
    expert_cols = ['run_id','model_display_name','article_id','article_label','scenario','generated_output']
    expert_df = scored_df[expert_cols].copy()
    expert_df['expert_label'] = ''
    expert_df['expert_note'] = ''
    expert_df.to_csv(expert_dir / 'outputs_for_expert.csv', index=False, encoding='utf-8')

    print('Analisis selesai.')
    print(f'- {outputs_root / "all_scored_outputs.csv"}')
    print(f'- {summaries_dir / "scenario_summary.csv"}')
    print(f'- {summaries_dir / "anova_summary.csv"}')
    print(f'- {expert_dir / "outputs_for_expert.csv"}')


if __name__ == '__main__':
    main()
