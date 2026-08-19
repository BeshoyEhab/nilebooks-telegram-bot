"""
Telegram support bot for Nile Books, a fictional Cairo bookstore.

Pipeline: user message -> BM25 retrieval over the real catalog (24 books)
+ store policies -> top matches injected as grounding context into the LLM
prompt -> reply in Telegram.

Run:
    python main.py
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, ContextTypes, MessageHandler, CommandHandler, filters

from retrieval import StoreRetriever
from providers import get_provider

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
BOOKS_PATH = BASE_DIR / "data" / "books.json"
POLICIES_PATH = BASE_DIR / "data" / "policies.json"
LOG_PATH = BASE_DIR / "conversations.jsonl"
MAX_HISTORY_TURNS = 6

SYSTEM_PROMPT = """You are the customer support assistant for Nile Books, an online and physical bookstore in Cairo.
Answer the customer's question using ONLY the store data provided below (book details or policy info). Be warm, concise, and specific — mention real prices, stock, and details when relevant.
If the data below does not answer the question, say you're not sure and offer to check with the team — do not make anything up.

Store data:
{context}
"""

FALLBACK_MESSAGE = (
    "I don't have that information on hand — let me check with the team and get back to you. "
    "You can also visit us at 22 Mohamed Mahmoud Street, Downtown Cairo."
)


def format_book(book: dict) -> str:
    return (
        f"'{book['title']}' by {book['author']} ({book['genre']}) — "
        f"{book['price_egp']} EGP, {book['stock']} in stock, {book['format']}. "
        f"{book['description']}"
    )


user_histories: dict[int, list[dict]] = {}

retriever = StoreRetriever(str(BOOKS_PATH), str(POLICIES_PATH), format_book, score_threshold=2.0)
llm = get_provider()


def log_conversation(user_id: int, username: str, message: str, reply: str, matched: bool) -> None:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_id": user_id,
        "username": username,
        "message": message,
        "reply": reply,
        "matched": matched,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Welcome to Nile Books! 📚\n\n"
        "Ask me about any title, author, or genre we carry, or questions about delivery, "
        "returns, and payment — I've got our real catalog and store policies on hand."
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    user_id = user.id
    message = update.message.text

    results = retriever.retrieve(message, top_k=3)
    matched = retriever.has_confident_match(results)

    history = user_histories.setdefault(user_id, [])

    if matched:
        context_text = retriever.build_context(results)
        system_prompt = SYSTEM_PROMPT.format(context=context_text)
        try:
            reply = llm.generate(system_prompt, message, history)
        except Exception:
            logger.exception("LLM generation failed")
            reply = FALLBACK_MESSAGE
    else:
        reply = FALLBACK_MESSAGE

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": reply})
    user_histories[user_id] = history[-MAX_HISTORY_TURNS:]

    log_conversation(user_id, user.username or "unknown", message, reply, matched)
    await update.message.reply_text(reply)


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set in .env")

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Bot starting (provider=%s, catalog=%d books)...",
                os.getenv("LLM_PROVIDER", "groq"), len(retriever.entries))
    app.run_polling()


if __name__ == "__main__":
    main()
