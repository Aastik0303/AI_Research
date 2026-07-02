# SHL Conversational Assessment Recommender

FastAPI service for the SHL AI Intern assignment. It exposes:

- `GET /health` -> `{"status":"ok"}`
- `POST /chat` -> stateless conversational recommender response

The app uses the provided `shl_product_catalog.json` as the only recommendation source. It builds a FAISS index over catalog records with Hugging Face embeddings, routes the conversation through LangGraph, and uses Groq via LangChain when `GROQ_API_KEY` is available.

## Local Run

```powershell
pip install -r requirements.txt
$env:GROQ_API_KEY="your_key_here"
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Railway

Set these environment variables in Railway:

- `GROQ_API_KEY`
- `GROQ_MODEL` optional, default `llama-3.1-8b-instant`
- `HF_EMBEDDING_MODEL` optional, default `sentence-transformers/all-MiniLM-L6-v2`

Railway can use either the included `Procfile` or `railway.json` start command.

## Example

```json
{
  "messages": [
    {"role": "user", "content": "Hiring a mid-level Java developer who works with stakeholders"}
  ]
}
```

Response shape:

```json
{
  "reply": "string",
  "recommendations": [
    {"name": "string", "url": "string", "test_type": "string"}
  ],
  "end_of_conversation": false
}
```
