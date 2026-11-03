# Arabic Text-to-SQL using RAG, Gemini, and Silma Matryoshka

[![tests](https://github.com/abdallahelarabyy/ArabicText-To-SQL/actions/workflows/tests.yml/badge.svg)](https://github.com/abdallahelarabyy/ArabicText-To-SQL/actions/workflows/tests.yml)

## Overview

This project implements an Arabic Natural Language to SQL Translation system using a Retrieval-Augmented Generation (RAG) architecture. The goal is to enable Arabic-speaking users to interact with databases using natural language instead of writing SQL queries manually.

The system combines semantic retrieval with Large Language Models (LLMs) to generate accurate SQL statements from Arabic questions. It utilizes Silma Matryoshka Embeddings for semantic search, Google Gemini for SQL generation, and FastAPI for serving the application.

---

## Features

* Convert Arabic natural language questions into SQL queries.
* Retrieval-Augmented Generation (RAG) pipeline.
* Semantic search using vector embeddings.
* Google Gemini integration for SQL generation.
* FastAPI REST API endpoints.
* Built-in web interface for asking questions in the browser.
* Arabic language support.
* Example retrieval for context-aware SQL generation.
* Evaluation script with exact-match and execution-accuracy metrics, leak-free retrieval.
* Docker image and unit tests (GitHub Actions).

---

## System Architecture

```text
User Question (Arabic)
          │
          ▼
  Silma Matryoshka
     Embeddings
          │
          ▼
   FAISS Vector Index
 (Semantic Retrieval)
          │
          ▼
 Retrieve Top-K Similar
 Question-SQL Examples
          │
          ▼
 Prompt Construction
          │
          ▼
    Google Gemini
          │
          ▼
 Generated SQL Query
          │
          ▼
      FastAPI API
```

---

## Dataset

The system uses `data/AR_spider.jsonl`, which holds 6,396 question-SQL pairs from the [Spider](https://yale-lily.github.io/spider) cross-domain text-to-SQL benchmark (Yu et al., 2018). Each English question is paired with an Arabic translation.

Example record:

```json
{
  "question": "How many heads of the departments are older than 56 ?",
  "arabic": "كم عدد رؤساء الأقسام الذين تزيد أعمارهم عن 56 سنة؟",
  "query": "SELECT count(*) FROM head WHERE age  >  56",
  "db_id": "department_management"
}
```

### Dataset Fields

| Field    | Description                       |
| -------- | --------------------------------- |
| question | Original English question         |
| arabic   | Arabic translation of the question |
| query    | Corresponding SQL query           |
| db_id    | Target database identifier        |

---

## Methodology

### 1. Text Embedding

Each Arabic question is converted into a vector representation using:

* [Silma Matryoshka Embedding Model](https://huggingface.co/silma-ai/silma-embedding-matryoshka-v0.1)

These embeddings capture semantic meaning and enable similarity-based retrieval.

### 2. Vector Database

Question-SQL pairs are stored as vectorized chunks.

The vector database allows:

* Semantic similarity search
* Fast retrieval of relevant examples
* Context-aware SQL generation

### 3. Retrieval-Augmented Generation (RAG)

The RAG workflow consists of:

1. User submits an Arabic question.
2. The question is embedded.
3. Similar examples are retrieved from the vector database.
4. Retrieved examples are injected into the prompt.
5. Google Gemini generates the SQL query.
6. The generated SQL query is returned to the user.

### 4. Prompt Engineering

Carefully designed prompts guide Gemini to:

* Understand Arabic user intent.
* Utilize retrieved examples.
* Generate syntactically correct SQL.
* Follow database schema constraints.

---

## Getting Started

### 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scriptsctivate
pip install -r requirements.txt
```

### 2. Add your Gemini API key

```bash
cp .env.example .env
# then edit .env and set GEMINI_API_KEY
```

Get a key from [Google AI Studio](https://aistudio.google.com/app/apikey). You can also set `GEMINI_MODEL` to choose a different Gemini model. The default is `gemini-2.5-flash`.

### 3. Run the app

```bash
python rag_api.py
```

Open <http://localhost:8000> to use the web interface. The interactive API docs are at <http://localhost:8000/docs>.

The first run downloads the embedding model and builds a FAISS index in `indexes/`. Later runs load the saved index.

### Command-line usage

```bash
python rag_system.py --question "كم عدد رؤساء الأقسام الذين تزيد أعمارهم عن 56 سنة؟"
python rag_system.py --interactive
python rag_system.py --rebuild --question "..."   # force-rebuild the index
```

### Docker

```bash
docker build -t arabic-text-to-sql .
docker run --env-file .env -p 8000:8000 arabic-text-to-sql
```

### Tests

```bash
pip install pytest
pytest
```

The unit tests mock the Gemini API, so they need no API key or model download.

---

## Evaluation

### Retrieval quality (measured)

Measured on 300 randomly sampled Arabic questions. Each question's own entry, and any entry with the same question text, was excluded from the index, so a question can never retrieve itself.

| Metric | Value |
| --- | --- |
| Top-1 retrieved example is from the correct database | **80.7%** |
| Exact gold SQL appears among the top-5 retrieved examples | **42.3%** |

Retrieval usually lands on the right database, so Gemini sees real table and column names. For about 4 in 10 questions, Spider also contains a paraphrase with exactly the same SQL.

### End-to-end SQL accuracy

`evaluate.py` runs the full pipeline (retrieval + Gemini) on a random sample, with the same self-exclusion. It reports:

* **Exact match:** the normalized generated SQL equals the gold SQL. This is stricter than Spider's official component match.
* **Execution accuracy:** both queries return the same rows. This needs the [Spider databases](https://yale-lily.github.io/spider).

```bash
python evaluate.py --limit 100 --delay 4                             # exact match only
python evaluate.py --limit 100 --spider-db-dir spider/database       # + execution accuracy
```

Per-example predictions are saved to `results/eval_predictions.jsonl` and the summary to `results/eval_summary.json`.

---

## API Endpoints

### Generate SQL from an Arabic question

```http
POST /query
```

Request:

```json
{
  "question": "كم عدد رؤساء الأقسام الذين تزيد أعمارهم عن 56 سنة؟",
  "top_k": 5
}
```

`top_k` sets how many similar examples are retrieved for the prompt. It is optional and defaults to 5.

Response:

```json
{
  "sql_query": "SELECT count(*) FROM head WHERE age > 56"
}
```

### Build or rebuild the index

```http
POST /build_index
```

Request:

```json
{
  "jsonl_path": "data/AR_spider.jsonl",
  "force_rebuild": true
}
```

---

## Project Structure

```
├── data/
│   └── AR_spider.jsonl   # Arabic Spider question-SQL pairs
├── static/
│   └── index.html        # Web interface
├── embedding.py          # Silma Matryoshka embedding wrapper (SentenceTransformers)
├── vector_db.py          # FAISS index: build, save, load, search
├── llm.py                # Gemini prompt construction and SQL extraction
├── rag_system.py         # RAG pipeline + command-line interface
├── rag_api.py            # FastAPI app
├── evaluate.py           # End-to-end evaluation (EM / execution accuracy)
├── sql_eval.py           # SQL normalization and execution comparison
├── tests/                # Unit tests (Gemini mocked)
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## Technologies Used

* Python
* FastAPI
* Google Gemini (`google-genai` SDK)
* Retrieval-Augmented Generation (RAG)
* Silma Matryoshka Embeddings
* FAISS
* JSONL Dataset
* SQL
* Natural Language Processing (NLP)

---

## Example

### Input

```text
كم عدد رؤساء الأقسام الذين تزيد أعمارهم عن 56 سنة؟
```

### Expected SQL (from the dataset)

```sql
SELECT count(*) FROM head WHERE age > 56
```

---

## Challenges

* Handling ambiguous Arabic expressions.
* Aligning generated SQL with target database schemas.
* Improving retrieval quality for unseen questions.
* Ensuring SQL correctness across different domains.

---

## Future Improvements

* Support multiple SQL dialects.
* Fine-tune Arabic embedding models.
* Add schema-aware retrieval.
* Integrate execution feedback for query validation.
* Include the database schema (from Spider's `tables.json`) in the prompt.
* Publish end-to-end EM / execution-accuracy results with `evaluate.py`.

---

## Conclusion

This project demonstrates the effectiveness of combining Retrieval-Augmented Generation with Large Language Models for Arabic Text-to-SQL tasks. By leveraging semantic retrieval and contextual prompting, the system generates accurate and meaningful SQL queries from natural language Arabic inputs, making database interaction more accessible for Arabic-speaking users.
