# RAG Evaluation Suite

A rigorous, component-first evaluation harness for a Retrieval-Augmented Generation (RAG) pipeline, built with [DeepEval](https://docs.confident-ai.com/) and LangChain. Rather than eyeballing outputs, every part of the RAG system — retriever, generator, and the pipeline as a whole — is scored against golden datasets using reproducible, LLM-judged metrics.

## Why this project

RAG systems fail in two places: the **retriever** returns the wrong documents, or the **generator** ignores good context and hallucinates anyway. Knowing *which* one failed matters — you can't fix what you can't isolate. This project builds an evaluation suite that tests each component **in isolation** before testing the system end-to-end, following the same principle as unit tests vs. integration tests in traditional software.

## What's inside

### RAG Pipeline
- **Retriever** (`src/retriever.py`) — loads course transcripts (`.vtt`), strips timestamps, chunks with `RecursiveCharacterTextSplitter` (1000/150), embeds with OpenAI `text-embedding-3-large`, and persists to a local Chroma store
- **Reranker** (`src/reranker.py`) — a two-stage retriever: over-fetches candidates with the bi-encoder, then re-scores them with a `cross-encoder/ms-marco-MiniLM-L-6-v2` cross-encoder and keeps the top-k
- **Generator** (`src/generator.py`) — a faithfulness-first prompt (`gpt-4o-mini`, temperature 0) that answers strictly from provided context and explicitly abstains when the context is insufficient
- **Pipeline** (`src/rag_pipeline.py`) — wires retrieval (with reranking) and generation together, returning the query, retrieved context, and answer as a single unit for evaluation

### Evaluation Layer
- **Retriever eval** (`evals/eval_retriever.py`, `evals/eval_retriever_with_reranker.py`) — scores `ContextualRecallMetric` and `ContextualPrecisionMetric` against a golden set, with and without reranking, so the two can be compared directly
- **Generator eval** (`evals/eval_generator.py`) — evaluates `FaithfulnessMetric` and `AnswerRelevancyMetric` with the generator fed **known-good golden context**, isolating generator quality from retriever quality
- **Full pipeline eval** (`evals/eval_rag_pipeline.py`) — runs the live pipeline end-to-end and scores the complete **RAG triad**: `ContextualRelevancyMetric`, `FaithfulnessMetric`, `AnswerRelevancyMetric`
- **Metric introduction** (`deepeval_intro.py`) — a minimal example demonstrating a passing vs. failing case on `AnswerRelevancyMetric`

### Golden Datasets
- **`goldens/retriever_goldens.json`** — 15 hand-authored query/ideal-answer pairs with source attribution, used to score retriever recall and precision
- **`goldens/faithfulness_dataset.json`** — hand-curated query + known-good context pairs, used to isolate and score the generator
- **`goldens/generate_goldens.py`** — uses DeepEval's `Synthesizer` to auto-generate draft golden Q&A pairs directly from source transcript chunks, for bootstrapping a larger eval set (output explicitly flagged for human review before use)

## Architecture

```mermaid
flowchart TD
    subgraph Ingest["Ingestion"]
        VTT[Transcript .vtt files] --> CH["RecursiveCharacterTextSplitter<br/>chunk_size=1000, overlap=150"]
        CH --> EMB["OpenAI Embeddings<br/>text-embedding-3-large"]
        EMB --> STORE[(Chroma Vector Store)]
    end

    subgraph Pipeline["RAG Pipeline"]
        Q[Query] --> RET["Retriever<br/>similarity search, fetch_k=10"]
        STORE --> RET
        RET --> RR["Cross-Encoder Reranker<br/>ms-marco-MiniLM-L-6-v2<br/>keep top_k=5"]
        RR --> GEN["Generator<br/>gpt-4o-mini, faithfulness-first prompt"]
        GEN --> ANS[Answer]
    end

    subgraph Goldens["Golden Datasets"]
        G1["retriever_goldens.json<br/>hand-authored"]
        G2["faithfulness_dataset.json<br/>hand-authored"]
        G3["Synthesizer<br/>auto-generated drafts"]
    end

    subgraph Eval["DeepEval Evaluation Layer"]
        E1["eval_retriever.py<br/>ContextualRecall + ContextualPrecision"]
        E2["eval_retriever_with_reranker.py<br/>same metrics, reranked"]
        E3["eval_generator.py<br/>Faithfulness + AnswerRelevancy<br/>(isolated — fed golden context)"]
        E4["eval_rag_pipeline.py<br/>RAG Triad: ContextualRelevancy +<br/>Faithfulness + AnswerRelevancy"]
    end

    G1 --> E1
    G1 --> E2
    G2 --> E3
    G2 --> E4
    RET --> E1
    RR --> E2
    GEN -.isolated.-> E3
    Pipeline --> E4

    E1 --> R1[LLM-Judged Report]
    E2 --> R1
    E3 --> R1
    E4 --> R1
```

## Evaluation Design

| Test | Isolates | Metrics | Golden Source |
|---|---|---|---|
| `eval_retriever.py` | Retriever only (no reranking) | Contextual Recall, Contextual Precision | `retriever_goldens.json` |
| `eval_retriever_with_reranker.py` | Retriever + reranker | Contextual Recall, Contextual Precision | `retriever_goldens.json` |
| `eval_generator.py` | Generator only (golden context injected) | Faithfulness, Answer Relevancy | `faithfulness_dataset.json` |
| `eval_rag_pipeline.py` | Full live pipeline | RAG Triad (Contextual Relevancy, Faithfulness, Answer Relevancy) | `faithfulness_dataset.json` |

Judge models are pinned per script (`gpt-4.1-mini` / `gpt-4o-mini`) for reproducibility, and hyperparameters (chunk size, top-k, embedding model) are logged with retriever eval runs so results can be compared across configuration changes.

## Tech Stack

| Layer | Technology |
|---|---|
| Evaluation framework | DeepEval (built on `pytest`) |
| Orchestration | LangChain, LangChain Core |
| Vector store | ChromaDB |
| Embeddings | OpenAI `text-embedding-3-large` |
| Reranking | `sentence-transformers` cross-encoder (`ms-marco-MiniLM-L-6-v2`) |
| Generation | OpenAI `gpt-4o-mini` |
| Judge models | `gpt-4.1-mini`, `gpt-4o-mini` (pinned per eval script) |
| Golden data synthesis | DeepEval `Synthesizer` |

## Getting Started

### Prerequisites
- Python 3.10+
- An OpenAI API key

### Installation

```bash
git clone <your-repo-url>
cd <repo-name>

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install deepeval langchain langchain-openai langchain-chroma \
            langchain-text-splitters sentence-transformers python-dotenv
```

### Configuration

```
OPENAI_API_KEY=sk-your-key-here
```

### Build the vector store

```bash
python -m src.retriever
```

### Run the evaluations

```bash
# Retriever, without reranking
python -m evals.eval_retriever

# Retriever, with reranking
python -m evals.eval_retriever_with_reranker

# Generator, in isolation (faithfulness / relevancy)
python -m evals.eval_generator

# Full pipeline, RAG triad
python -m evals.eval_rag_pipeline
```

Each script prints a DeepEval report per test case, with pass/fail against the configured threshold and an LLM-generated reason for each score.

### Generate additional golden data (optional)

```bash
python -m goldens.generate_goldens
```

Draft goldens are synthesized from source transcript chunks and written to `goldens/retriever_deepeval_goldens.json` — review and correct every entry before merging into the trusted golden set (the synthesizer doesn't know source attribution or verify factual grounding).

## Project Structure

```
.
├── src/
│   ├── retriever.py           # load, chunk, embed, build Chroma retriever
│   ├── reranker.py            # cross-encoder reranking wrapper
│   ├── generator.py           # faithfulness-first answer generation
│   └── rag_pipeline.py        # retrieve → rerank → generate, unified
├── evals/
│   ├── eval_retriever.py
│   ├── eval_retriever_with_reranker.py
│   ├── eval_generator.py
│   └── eval_rag_pipeline.py
├── goldens/
│   ├── retriever_goldens.json
│   ├── faithfulness_dataset.json
│   ├── retriever_deepeval_goldens.json   # synthesized drafts
│   └── generate_goldens.py
├── deepeval_intro.py            # minimal DeepEval usage example
└── data/                        # source .vtt transcripts (not included)
```

## Design Notes

- **Isolation is the point.** The generator eval deliberately bypasses the retriever and is fed golden context, so a low faithfulness score can only mean the generator hallucinated — not that retrieval failed upstream.
- **Reranking is A/B-able.** Because the base retriever and reranked retriever are evaluated with identical metrics and golden sets, their reports can be diffed directly to quantify the value the reranker adds.
- **Synthetic goldens are explicitly unverified.** `generate_goldens.py` prints a review warning and tags every synthesized row with `source: "TODO-verify"` — synthetic data augments the golden set but never silently replaces human-authored ground truth.

## License

Add a license of your choice (e.g., MIT).
