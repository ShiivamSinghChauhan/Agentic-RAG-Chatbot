# Agentic RAG Chatbot

A chat assistant that decides which tool a question needs. It can search PDFs you upload, search the web, check the weather, convert currency, get a stock price and do arithmetic. It can also answer directly when no tool is needed.

**Live demo:** https://agentic-rag--chatbot.streamlit.app/

## Features

- Replies appear word by word
- Chats are saved in PostgreSQL, so you can reopen or delete them
- Each chat has its own uploaded PDFs
- Answers from PDFs show the file name and page number
- The tool being used is shown while the assistant works
- Runs can be traced in LangSmith

## How it works

The workflow is a LangGraph loop with two steps. The model either answers or asks for a tool. The tool runs, its result goes back to the model, and this repeats until the model answers.

Uploaded PDFs are split into chunks of 1,000 characters, turned into embeddings with `all-MiniLM-L6-v2` and stored in a FAISS index for that chat. The four closest chunks are returned for each search.

| Tool | Source |
|---|---|
| Search uploaded PDFs | FAISS |
| Web search | DuckDuckGo |
| Weather | Open-Meteo |
| Currency conversion | Frankfurter |
| Stock price | Alpha Vantage |
| Calculator | Local code |

## Built with

LangGraph, LangChain, Groq (`gpt-oss-20b` by default), FAISS, Hugging Face embeddings, PostgreSQL, Streamlit, LangSmith and RAGAS.

## Run it

Needs Python 3.13, [uv](https://docs.astral.sh/uv/), Docker (for PostgreSQL) and a Groq API key.

Copy `.env.example` to `.env` and fill in your keys. The Alpha Vantage key is needed only for stock prices, and the LangSmith key only for tracing. Without a LangSmith key, set `LANGSMITH_TRACING=false`.

```bash
docker compose up -d
uv sync
uv run streamlit run app.py
```

## Evaluation

`evaluate.py` asks the assistant the questions in `eval/questions.json`: 22 in total, 16 about the sample handbook (`eval/handbook.pdf`), 5 that each need a different tool, and 1 that needs no tool.

It measures:

| Measure | Meaning |
|---|---|
| Tool choice | Did the assistant use the expected tool? |
| Faithfulness | Is the answer supported by the retrieved text? |
| Answer relevancy | Does the answer address the question? |
| Context precision | Is the retrieved text useful for the answer? |
| Context recall | Does the retrieved text contain what the answer needs? |

The last four are RAGAS metrics, scored on the handbook questions.

```bash
uv run python evaluate.py
```

Results for each question are saved to `eval/results.csv`. If a LangSmith key is set, the scores are also attached to the runs in LangSmith.

## Files

| File | What it does |
|---|---|
| `chatbot/graph.py` | The LangGraph workflow and saved chats |
| `chatbot/rag.py` | PDF reading, indexing and search |
| `chatbot/tools.py` | The tools |
| `app.py` | Streamlit interface |
| `evaluate.py` | Tool choice and RAGAS evaluation |
