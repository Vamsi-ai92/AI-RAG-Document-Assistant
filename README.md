# AI RAG Document Assistant

A portfolio-ready Retrieval-Augmented Generation (RAG) application that answers questions about your own text documents using semantic search and an LLM.

## Features
- Upload `.txt` and `.md` documents
- Split documents into overlapping chunks
- Retrieve relevant passages using sentence-transformer embeddings
- Generate grounded answers with an OpenAI-compatible API
- Show source passages and filenames
- Streamlit interface

## Architecture
Documents → chunking → embeddings → cosine similarity search → prompt with sources → LLM answer

## Quick start
1. Install Python 3.10+.
2. Run `pip install -r requirements.txt`.
3. Set `OPENAI_API_KEY` in your environment.
4. Run `streamlit run app.py`.
5. Upload documents, then ask questions.

The embedding model downloads on first run. The app sends retrieved document excerpts to the configured LLM API, so avoid uploading sensitive documents.

## Environment
- `OPENAI_API_KEY` (required for answer generation)
- `OPENAI_MODEL` (optional, defaults to `gpt-4o-mini`)

## Engineering notes
This is a small demonstration rather than a production deployment. The vector index is in memory, documents are not persisted, and there is no authentication. Production extensions include evaluation datasets, persistent vector storage, observability, access control, and prompt-injection defenses.

## Resume bullet (use only after running and understanding the project)
Built a document-question-answering application with semantic retrieval, sentence-transformer embeddings, grounded LLM generation, and source attribution using Python and Streamlit.

## License
MIT
