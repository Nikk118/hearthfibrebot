# Hearth Fibre Help Centre Bot

A CLI-based Retrieval-Augmented Generation (RAG) application for answering customer support questions using Hearth Fibre's help centre articles.

## Tech Stack
- Python
- Sentence Transformers (`all-MiniLM-L6-v2`)
- FAISS (`faiss-cpu`, `IndexFlatIP` for cosine similarity)
- Gemini API (`google-genai`)
- `pandas` & `python-dotenv`

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure your Gemini API key:
   ```bash
   copy .env.example .env
   ```
   Edit `.env` and set `GEMINI_API_KEY`.

## Usage

### Interactive Chatbot
```bash
python main.py
```
Type your question at the prompt, or type `exit` to quit.

### Batch Evaluation (`outputs/answers.csv`)
```bash
python main.py --evaluate
```
Processes all 60 questions in `data/questions.csv` and writes `outputs/answers.csv` with columns `id,answer,article_ids`.

### Rebuild Vector Index
```bash
python main.py --rebuild
```
Re-reads `data/articles/*.md`, regenerates embeddings, and rebuilds `vector_store/`.
