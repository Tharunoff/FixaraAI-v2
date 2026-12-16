# Fixara AI

Answers questions about industrial equipment from its own manuals, and shows which part of the manual the answer came from.

A technician types something like "What is error code F241 on the ACS880?" Fixara finds the most relevant pages in the manuals, and a language model is told to answer from those pages alone, so answers stay tied to the manuals.

## How it works

1. `ingest.py` reads every PDF in `docs/`, splits it into short passages and stores them in a local Chroma database with sentence embeddings (all-MiniLM-L6-v2).
2. `app.py` is a Streamlit app. It finds the three closest passages to the question and asks Llama 3.1 (through Groq) to answer from those passages alone, then shows the sources.

The manuals and their search index stay on your machine; only the question and the matching passages are sent to the model.

## Run it

```
pip install -r requirements.txt
mkdir docs            # put your equipment manuals (PDF) here
python ingest.py      # builds the search index in db/
set GROQ_API_KEY=...  # on macOS or Linux: export GROQ_API_KEY=...
streamlit run app.py
```

## Built with

Python, LangChain, Chroma, sentence-transformers, Groq (Llama 3.1 8B), Streamlit, PyMuPDF.
