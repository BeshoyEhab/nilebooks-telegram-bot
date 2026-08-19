# Nile Books — Telegram Support Bot

A RAG-powered customer support bot for a fictional Cairo bookstore, built on
a real 24-book catalog and 10 store policies rather than toy Q&A pairs.

Retrieval uses BM25 (`rank_bm25`) — a proper lexical search algorithm from
the same family Elasticsearch uses by default — instead of a large embedding
model, so setup takes seconds with no model weights to download.

## How it works

1. At startup, every book (title, author, genre, price, stock, format,
   description) and every store policy is tokenized and indexed with BM25.
2. Each incoming message is tokenized the same way and scored against the
   whole index — the top 3 matches come back ranked by relevance.
3. If the best match clears a confidence threshold, those catalog/policy
   entries are injected into the LLM's system prompt as grounding context.
4. If nothing matches well, the bot admits it doesn't know rather than
   guessing — it only ever talks about books/policies actually in the data.
5. Every exchange is logged to `conversations.jsonl` for a simple audit trail.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env`:
- `TELEGRAM_BOT_TOKEN` — create a bot via [@BotFather](https://t.me/BotFather)
- `LLM_PROVIDER` — `groq` (fast, generous free tier) or `gemini`
- The matching API key for whichever provider you choose

Run:

```bash
python main.py
```

Message the bot on Telegram. Try: "do you have dune", "how much is atomic
habits", "what's your return policy", "books by naguib mahfouz" — and
something unrelated to see the fallback response.

## Deploying (Railway / Render free tier)

1. Push this repo to GitHub (already done if you're reading this here).
2. Railway/Render → New Project → Deploy from GitHub → select the repo.
3. Set the env vars from `.env.example` in the dashboard.
4. Start command: `python main.py`
5. Uses long polling, so no public URL or webhook config is needed.

## Scaling the catalog

`data/books.json` currently has 24 real, well-known titles. To scale this up:
- Kaggle has usable book datasets — search "goodbooks-10k" or "Amazon Books
  Dataset" for tens of thousands of real titles with author, genre, and
  rating fields that can be remapped into this schema.
- The Google Books API (`books.googleapis.com`) can backfill descriptions
  and metadata for specific titles if you want to expand the catalog live.

No code changes needed — `retrieval.py` re-indexes whatever's in
`data/books.json` and `data/policies.json` at startup.

## Files

| File | Purpose |
|---|---|
| `main.py` | Bot entrypoint, message handling, history, logging |
| `retrieval.py` | BM25 retrieval over catalog + policies |
| `providers.py` | Groq / Gemini interchangeable LLM abstraction |
| `data/books.json` | Book catalog (24 titles) |
| `data/policies.json` | Store policies (delivery, returns, payment, etc.) |

## Tech stack

Python · python-telegram-bot · rank_bm25 · Groq / Gemini
