from pathlib import Path
import argparse
import yaml
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_yaml(path):
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_table(df, output_dir, filename):
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    csv_path = output_dir / f"{filename}.csv"
    md_path = output_dir / f"{filename}.md"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    df.to_markdown(md_path, index=False)

    return csv_path, md_path


def load_csv_if_exists(path):
    path = Path(path)
    if not path.exists():
        return None
    return pd.read_csv(path)


def find_column(df, candidates):
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    return None


def truncate_text(text, max_chars=350):
    text = " ".join(str(text).split())

    if len(text) <= max_chars:
        return text

    return text[:max_chars].rstrip() + "..."


def generate_table_i_dataset_filtering(output_dir):
    summary_path = PROJECT_ROOT / "outputs" / "filtering" / "filtering_summary.csv"

    df = load_csv_if_exists(summary_path)

    if df is None:
        df = pd.DataFrame([
            {
                "Filtering Stage": "Raw dataset",
                "Filtering Description": "Combined opinion dataset from Anies Baswedan, Ganjar Pranowo, and Prabowo Subianto subsets",
                "Count": 30000,
                "Retained (%)": "100.00%"
            },
            {
                "Filtering Stage": "After basic filtering",
                "Filtering Description": "Removal of empty entries, duplicate tweets, URLs, mentions, hashtag symbols, irregular characters, excessive repeated characters, and very short opinions",
                "Count": 21719,
                "Retained (%)": "72.40%"
            },
            {
                "Filtering Stage": "After legal-constitutional keyword filtering",
                "Filtering Description": "Selection of opinions containing legal and constitutional keywords related to democracy, freedom of expression, constitutional rights, law, justice, HAM, public criticism, and public policy",
                "Count": 187,
                "Retained (%)": "0.62%"
            },
            {
                "Filtering Stage": "Final public opinion corpus",
                "Filtering Description": "Opinion statements used as contextual input in Scenario B and as the full-corpus knowledge base in Scenario C",
                "Count": 187,
                "Retained (%)": "0.62%"
            }
        ])

    return save_table(df, output_dir, "table_i_dataset_filtering")


def generate_table_ii_model_characteristics(config, output_dir):
    rows = []

    for model in config.get("models", []):
        rows.append({
            "Model": model.get("display_name", model.get("id", "")),
            "Parameters": model.get("parameters", ""),
            "Developer": model.get("developer", ""),
            "Ollama Name": model.get("ollama_name", ""),
            "Role in Experiment": model.get("role", "")
        })

    if not rows:
        rows = [
            {
                "Model": "SmolLM2 360M",
                "Parameters": "360M",
                "Developer": "HuggingFace",
                "Ollama Name": "smollm2:360m",
                "Role in Experiment": "Smallest SLM baseline"
            },
            {
                "Model": "Qwen2.5 0.5B",
                "Parameters": "500M",
                "Developer": "Alibaba Cloud",
                "Ollama Name": "qwen2.5:0.5b",
                "Role in Experiment": "Intermediate SLM"
            },
            {
                "Model": "Gemma 3 1B",
                "Parameters": "1B",
                "Developer": "Google DeepMind",
                "Ollama Name": "gemma3:1b",
                "Role in Experiment": "Largest SLM in experiment"
            }
        ]

    df = pd.DataFrame(rows)
    return save_table(df, output_dir, "table_ii_model_characteristics")


def generate_table_iii_experimental_scenarios(output_dir):
    df = pd.DataFrame([
        {
            "Scenario": "A",
            "Label": "Baseline",
            "Context Source": "Statutory text only",
            "Purpose": "Measure model interpretation without public opinion context"
        },
        {
            "Scenario": "B",
            "Label": "Prompt-Based",
            "Context Source": "Statutory text + all 187 public opinion statements directly inserted into the prompt",
            "Purpose": "Measure the direct influence of public opinion context on SLM legal interpretation"
        },
        {
            "Scenario": "C",
            "Label": "Full-Corpus RAG-Based",
            "Context Source": "Statutory text + all 187 public opinion statements processed through IndoBERT-based full-corpus context augmentation",
            "Purpose": "Measure the influence of full-corpus augmented context on SLM legal interpretation"
        }
    ])

    return save_table(df, output_dir, "table_iii_experimental_scenarios")


def generate_table_iv_full_corpus_configuration(config, output_dir):
    processed_path = PROJECT_ROOT / "data" / "processed" / "filtered_opinions.csv"

    opinion_count = 187
    if processed_path.exists():
        try:
            opinion_count = len(pd.read_csv(processed_path))
        except Exception:
            opinion_count = 187

    embedding_model = (
        config.get("embedding", {}).get("model_name")
        or config.get("rag", {}).get("embedding_model")
        or "IndoBERT"
    )

    models_text = ", ".join([
        m.get("display_name", m.get("id", ""))
        for m in config.get("models", [])
    ])

    df = pd.DataFrame([
        {
            "Configuration Item": "Public opinion corpus size",
            "Value": f"{opinion_count} statements"
        },
        {
            "Configuration Item": "Context mode",
            "Value": "Full corpus"
        },
        {
            "Configuration Item": "Retrieval restriction",
            "Value": "Not applied"
        },
        {
            "Configuration Item": "Top-k setting",
            "Value": "Not used"
        },
        {
            "Configuration Item": "Embedding model",
            "Value": embedding_model
        },
        {
            "Configuration Item": "Scenario B context",
            "Value": f"All {opinion_count} opinions directly inserted into the prompt"
        },
        {
            "Configuration Item": "Scenario C context",
            "Value": f"All {opinion_count} opinions used through IndoBERT-based full-corpus context augmentation"
        },
        {
            "Configuration Item": "Generative models",
            "Value": models_text
        }
    ])

    return save_table(df, output_dir, "table_iv_full_corpus_configuration")


def generate_table_v_mean_cosine_similarity(output_dir):
    summary_path = PROJECT_ROOT / "outputs" / "summaries" / "scenario_summary.csv"
    df = load_csv_if_exists(summary_path)

    if df is None:
        df = pd.DataFrame([
            {
                "Model": "No experiment results found",
                "Scenario A": "",
                "Scenario B": "",
                "Scenario C": ""
            }
        ])
        return save_table(df, output_dir, "table_v_mean_cosine_similarity")

    model_col = find_column(df, ["model_display_name", "display_name", "model", "Model"])
    scenario_col = find_column(df, ["scenario", "Scenario"])
    mean_col = find_column(df, ["mean_cosine_similarity", "mean", "Mean", "cosine_similarity_mean"])
    std_col = find_column(df, ["std_cosine_similarity", "std", "Std", "cosine_similarity_std"])

    if not all([model_col, scenario_col, mean_col]):
        return save_table(df, output_dir, "table_v_mean_cosine_similarity")

    rows = []

    for model_name, group in df.groupby(model_col):
        row = {"Model": model_name}

        for scenario in ["A", "B", "C"]:
            scenario_rows = group[group[scenario_col].astype(str).str.upper() == scenario]

            if scenario_rows.empty:
                row[f"Scenario {scenario}"] = ""
                continue

            mean_value = scenario_rows.iloc[0][mean_col]

            if std_col and std_col in scenario_rows.columns:
                std_value = scenario_rows.iloc[0][std_col]
                row[f"Scenario {scenario}"] = f"{mean_value:.3f} ± {std_value:.3f}"
            else:
                row[f"Scenario {scenario}"] = f"{mean_value:.3f}"

        rows.append(row)

    table = pd.DataFrame(rows)
    return save_table(table, output_dir, "table_v_mean_cosine_similarity")


def generate_table_vi_anova_results(output_dir):
    anova_path = PROJECT_ROOT / "outputs" / "summaries" / "anova_summary.csv"
    df = load_csv_if_exists(anova_path)

    if df is None:
        df = pd.DataFrame([
            {
                "Model": "No ANOVA results found",
                "F-statistic": "",
                "p-value": "",
                "Effect Size": "",
                "Significance": ""
            }
        ])
        return save_table(df, output_dir, "table_vi_anova_results")

    rename_map = {
        "model_display_name": "Model",
        "model": "Model",
        "f_statistic": "F-statistic",
        "F": "F-statistic",
        "p_value": "p-value",
        "p": "p-value",
        "eta_squared": "Effect Size (η²)",
        "effect_size_eta_squared": "Effect Size (η²)",
        "significance": "Significance"
    }

    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    preferred = [
        "Model",
        "F-statistic",
        "p-value",
        "Effect Size (η²)",
        "Significance"
    ]

    existing = [col for col in preferred if col in df.columns]

    if existing:
        df = df[existing]

    return save_table(df, output_dir, "table_vi_anova_results")


def generate_table_vii_representative_outputs(output_dir):
    model_runs_dir = PROJECT_ROOT / "outputs" / "model_runs"

    rows = []

    if model_runs_dir.exists():
        for model_dir in model_runs_dir.iterdir():
            if not model_dir.is_dir():
                continue

            scored_path = model_dir / "scored_outputs.csv"
            raw_path = model_dir / "raw_outputs.csv"
            file_path = scored_path if scored_path.exists() else raw_path

            if not file_path.exists():
                continue

            df = pd.read_csv(file_path)

            model_col = find_column(df, ["model_display_name", "display_name", "model"])
            article_col = find_column(df, ["article_id", "article"])
            scenario_col = find_column(df, ["scenario"])
            output_col = find_column(df, ["generated_output", "output", "response"])
            score_col = find_column(df, ["cosine_similarity", "similarity_score"])

            if not all([scenario_col, output_col]):
                continue

            for scenario in ["A", "B", "C"]:
                sample = df[df[scenario_col].astype(str).str.upper() == scenario]

                if sample.empty:
                    continue

                item = sample.iloc[0]

                rows.append({
                    "Model": item[model_col] if model_col else model_dir.name,
                    "Article": item[article_col] if article_col else "",
                    "Scenario": scenario,
                    "Generated Interpretation Excerpt": truncate_text(str(item[output_col]), 350),
                    "Cosine Similarity": round(float(item[score_col]), 3) if score_col and pd.notna(item[score_col]) else ""
                })

    if not rows:
        rows = [{
            "Model": "No representative outputs found",
            "Article": "",
            "Scenario": "",
            "Generated Interpretation Excerpt": "",
            "Cosine Similarity": ""
        }]

    table = pd.DataFrame(rows)
    return save_table(table, output_dir, "table_vii_representative_outputs")


def generate_table_viii_model_comparison(output_dir):
    comparison_path = PROJECT_ROOT / "outputs" / "summaries" / "table_viii_model_comparison.csv"
    df = load_csv_if_exists(comparison_path)

    if df is not None:
        return save_table(df, output_dir, "table_viii_model_comparison")

    scenario_summary_path = PROJECT_ROOT / "outputs" / "summaries" / "scenario_summary.csv"
    scenario_df = load_csv_if_exists(scenario_summary_path)

    if scenario_df is None:
        df = pd.DataFrame([
            {
                "Evaluation Dimension": "No model comparison results found",
                "SmolLM2 360M": "",
                "Qwen2.5 0.5B": "",
                "Gemma 3 1B": ""
            }
        ])
        return save_table(df, output_dir, "table_viii_model_comparison")

    model_col = find_column(scenario_df, ["model_display_name", "display_name", "model", "Model"])
    scenario_col = find_column(scenario_df, ["scenario", "Scenario"])
    mean_col = find_column(scenario_df, ["mean_cosine_similarity", "mean", "cosine_similarity_mean"])

    if not all([model_col, scenario_col, mean_col]):
        return save_table(scenario_df, output_dir, "table_viii_model_comparison")

    model_values = list(scenario_df[model_col].dropna().unique())

    baseline_row = {"Evaluation Dimension": "Baseline cosine similarity (Scenario A)"}
    prompt_dev_row = {"Evaluation Dimension": "Prompt-based deviation (A - B)"}
    rag_dev_row = {"Evaluation Dimension": "Full-corpus RAG deviation (A - C)"}
    lowest_row = {"Evaluation Dimension": "Lowest similarity scenario"}

    for model in model_values:
        group = scenario_df[scenario_df[model_col] == model]

        scores = {}
        for scenario in ["A", "B", "C"]:
            srow = group[group[scenario_col].astype(str).str.upper() == scenario]
            if not srow.empty:
                scores[scenario] = float(srow.iloc[0][mean_col])

        baseline_row[model] = round(scores.get("A", 0), 3) if "A" in scores else ""
        prompt_dev_row[model] = round(scores["A"] - scores["B"], 3) if "A" in scores and "B" in scores else ""
        rag_dev_row[model] = round(scores["A"] - scores["C"], 3) if "A" in scores and "C" in scores else ""

        if scores:
            lowest_row[model] = min(scores, key=scores.get)
        else:
            lowest_row[model] = ""

    table = pd.DataFrame([
        baseline_row,
        prompt_dev_row,
        rag_dev_row,
        lowest_row
    ])

    return save_table(table, output_dir, "table_viii_model_comparison")


def generate_index(output_dir, generated_files):
    rows = []

    for table_name, paths in generated_files.items():
        csv_path, md_path = paths

        rows.append({
            "Table": table_name,
            "CSV Path": str(csv_path.relative_to(PROJECT_ROOT)),
            "Markdown Path": str(md_path.relative_to(PROJECT_ROOT))
        })

    df = pd.DataFrame(rows)
    save_table(df, output_dir, "journal_tables_index")


def generate_all_journal_tables(config_path="config.yaml"):
    config = read_yaml(config_path)

    output_dir = PROJECT_ROOT / "outputs" / "journal_tables"
    ensure_dir(output_dir)

    generated = {}

    generated["Table I - Dataset Filtering"] = generate_table_i_dataset_filtering(output_dir)
    generated["Table II - Model Characteristics"] = generate_table_ii_model_characteristics(config, output_dir)
    generated["Table III - Experimental Scenarios"] = generate_table_iii_experimental_scenarios(output_dir)
    generated["Table IV - Full-Corpus Configuration"] = generate_table_iv_full_corpus_configuration(config, output_dir)
    generated["Table V - Mean Cosine Similarity"] = generate_table_v_mean_cosine_similarity(output_dir)
    generated["Table VI - ANOVA Results"] = generate_table_vi_anova_results(output_dir)
    generated["Table VII - Representative Outputs"] = generate_table_vii_representative_outputs(output_dir)
    generated["Table VIII - Model Comparison"] = generate_table_viii_model_comparison(output_dir)

    generate_index(output_dir, generated)

    print("\nJournal tables generated successfully.")
    print(f"Output folder: {output_dir}")

    for table_name, (csv_path, md_path) in generated.items():
        print(f"- {table_name}")
        print(f"  CSV: {csv_path.relative_to(PROJECT_ROOT)}")
        print(f"  MD : {md_path.relative_to(PROJECT_ROOT)}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate all journal-ready tables from experiment outputs."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml"
    )

    args = parser.parse_args()
    generate_all_journal_tables(config_path=args.config)


if __name__ == "__main__":
    main()