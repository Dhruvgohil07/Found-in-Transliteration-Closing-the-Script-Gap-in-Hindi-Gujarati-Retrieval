# Found in Transliteration

**Search Hindi and Gujarati Wikipedia passages using queries typed in Latin script.**

A query like `kisan andolan news` can miss relevant Hindi passages because the query and the documents use different scripts. This DA-IICT Information Retrieval course project measures that drop and compares four ways to recover the lost ranking quality.

[Try the demo](#try-the-demo) · [See the results](#results) · [Explore the methods](#how-it-works) · [Reproduce the experiments](#reproduce-the-experiments)

## Results

Test **nDCG@10** measures how well relevant passages are ranked in the top 10. Higher is better.

| Query input and retriever | Hindi | Gujarati |
|---|---:|---:|
| Native script · BM25 | 0.3810 | 0.3564 |
| Native script · multilingual E5 | 0.6067 | 0.4325 |
| Natural romanization · raw BM25 | 0.0014 | 0.0129 |
| Natural romanization · raw multilingual E5 | 0.0133 | 0.0134 |
| Natural romanization · **Hybrid A** | **0.6115** | **0.4744** |

Hybrid A recovers **101%** of the Hindi gap and **110%** of the Gujarati gap relative to each language’s native and romanized E5 baselines. A value above 100% means the hybrid exceeds the native E5 reference. Each language uses a different collection and set of relevance judgments.

[Hindi results](results/tables/final_table_hi.md) · [Gujarati results](results/tables/final_table_gu.md) · [Cross-language comparison](results/tables/compare_hi_gu_test.md)

## How it works

| Approach | What changes |
|---|---|
| Query-side back-transliteration | IndicXlit turns Latin words back into native script. Dense E5 uses the top candidate per word, while BM25 can search several weighted candidates. |
| Document-side indexing | Normalize spellings, index romanized passages with character 4-grams, or fuse results from native and romanized indexes. |
| Dense fine-tuning | Train Hindi multilingual E5 on native, romanized, or mixed query sets paired with native passages and judged negatives. |
| Hybrid A | Combine normalized BM25 with top-5 candidates for Hindi or top-3 for Gujarati and off-the-shelf E5 with top-1 back-transliteration. The system interpolates min-max-normalized scores. |

<details>
<summary><strong>Datasets, query variants, and evaluation</strong></summary>

| Language | Collection | Train / tune / test queries |
|---|---|---:|
| Hindi | [MIRACL-hi](docs/data/data_card_hi.md), 506,264 Wikipedia passages | 1,168 / 100 / 250 |
| Gujarati | [IndicQA-gu + Wikipedia distractors](docs/data/data_card_gu.md), 51,129 passages | — / 100 / 500 |

The same query IDs and judgments are used for native queries, frozen Gemini-generated natural romanizations, and rule-based Uroman variants. Hindi also has 50 hand-romanized test queries. All parameter and checkpoint selection uses the tune split.

Evaluation reports nDCG@10, MRR@10, Recall@100, and Recall@1000, with Judged@10 as a coverage diagnostic. The analysis uses paired per-query tests with Bonferroni correction and examines spelling, code-mixing, named entities, and query length. Gujarati Wikipedia distractors are unjudged, so some relevant results may be missing from the judgments.

[Error analysis](results/tables/failure_buckets_hi_test.md) · [Qualitative examples](results/tables/examples_hi_test.md)

</details>

## Try the demo

From the repository root, use Python 3.11 in the `script-gap` conda environment and Java 17. The [environment setup](requirements.txt) and [demo guide](app/README.md) cover dependencies and how to build the indexes, embeddings, checkpoints, and SQLite passage stores needed for a fresh checkout. Docker runs IndicXlit for words outside the frozen candidate files.

```bash
conda activate script-gap
python -m scripts.check_env
streamlit run app/app.py
```

Pick Hindi or Gujarati and try a built-in example. The app shows raw BM25, back-transliterated BM25, dense retrieval, and Hybrid A side by side. It also shows the top back-transliteration and highlights query terms in the passages. Native-script queries skip back-transliteration.

## Reproduce the experiments

[Experiment configs](configs/) record parameters and seeds. [Scripts](scripts/) build data and indexes, train models, and run evaluation. [Source modules](src/) implement retrieval, training, evaluation, and demo logic. [Results](results/) contain aggregate and per-query metrics, tuning records, and figures. Large artifacts can be rebuilt from the documented configs.

<details>
<summary><strong>Example commands</strong></summary>

After preparing the required data and indexes, run the Hindi BM25 baseline and the tests from the repository root:

```bash
python -m scripts.run_baseline --config configs/baseline_bm25.yaml --split test
python -m pytest
```

[Full specification](docs/SPECS.md) · [Phase-by-phase roadmap](docs/plans/00-overview.md) · [Report source and build guide](docs/report/README.md)

</details>

The experimental setup draws on Chari, Ounis, and MacAvaney’s [*Lost in Transliteration: Bridging the Script Gap in Neural IR*](https://doi.org/10.1145/3726302.3730226), SIGIR 2025. [Reference paper notes](docs/paper_notes.md)
