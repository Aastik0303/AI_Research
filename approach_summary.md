# SHL Assessment Recommender Approach

I built a stateless FastAPI service with `GET /health` and `POST /chat`, matching the assignment schema exactly. Each `/chat` request carries the full history, so no server-side conversation state is required.

The knowledge base is the provided `shl_product_catalog.json`. The loader uses tolerant JSON parsing because the source file contains an unescaped control character, filters to valid catalog entries, normalizes SHL test-type codes from catalog keys, and never emits URLs outside the catalog. Each product is converted into a retrieval document containing name, URL, type, keys, job levels, languages, duration, remote/adaptive flags, and description.

Retrieval uses LangChain FAISS with Hugging Face embeddings (`sentence-transformers/all-MiniLM-L6-v2` by default). The LangGraph workflow first classifies the user turn as clarification, refusal, comparison, confirmation, or recommendation. It retrieves relevant catalog entries only when appropriate, then uses Groq through LangChain to produce a strict JSON response. A deterministic fallback keeps the service responsive if the LLM call fails, while still grounding all recommendations in retrieved catalog records.

The prompt instructs the model to clarify vague requests, accept refinements, compare assessments from catalog fields only, refuse legal/general hiring/prompt-injection requests, and return `recommendations: []` until it has committed to a shortlist. Returned recommendations are validated against the catalog URL map before the API responds.

Evaluation during development used the ten provided sample conversations, plus local endpoint checks for health, vague-query clarification, direct recommendation, completion confirmation, and out-of-scope refusal. The project includes `requirements.txt`, `Procfile`, and `railway.json`; Railway needs `GROQ_API_KEY` configured, with optional `GROQ_MODEL` and `HF_EMBEDDING_MODEL`.
