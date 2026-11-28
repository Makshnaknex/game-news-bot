"""Run one polling cycle, a preview, or an isolated diagnostic."""

import argparse
import logging
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

from .feeds import Feed, FeedError, fetch_feed, load_feeds, parse_feed
from .net import ServiceError
from .moderation import collect_previews, process_updates
from .services import (DEFAULT_MODEL, InvalidDraft, Groq, PricingError, Telegram,
                       render_post, validate_chat_id)
from .state import State, StateError, state_lock

ROOT = Path(__file__).resolve().parents[1]
MAX_MODEL_PER_RUN = 6
MAX_POSTS_PER_RUN = 2
TEST_HTML = ("<b>Тест новостного бота</b>\n\n"
             "Служебное сообщение для проверки Telegram Bot API.")
DEMO_DRAFT = (
    "Для вымышленной игры Skyline Atlas вышло обновление",
    "В обновлении 1.1 появились два маршрута и настройка размера субтитров.",
)


def required(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError("Задайте " + name)
    return value


def demo_article():
    feed = Feed("fixture", "Вымышленный источник", "https://example.org/rss",
                ("example.org",), True, "Синтетические данные")
    now = datetime(2026, 1, 10, 12, tzinfo=UTC)
    articles, _ = parse_feed((ROOT / "fixtures" / "demo.rss").read_bytes(), feed, now)
    return articles[0]


def show_preview(message):
    # Escape workflow command delimiters before displaying content in public CI logs.
    if os.environ.get("GITHUB_ACTIONS") == "true":
        message = message.replace("::", "∶∶").replace("##[", "＃＃[")
        for line in message.splitlines():
            print("  Черновик | " + line)
    else:
        print(message)


def collect(feeds, *, verify=False):
    articles, failed = [], 0
    now = datetime.now(UTC)
    for feed in feeds:
        try:
            batch, total = fetch_feed(feed, now)
        except FeedError as exc:
            logging.warning("RSS %s — %s", feed.id, exc)
            failed += 1
            continue
        articles.extend(batch)
        logging.info("RSS %s — записей в ленте %d, свежих допустимых %d",
                     feed.id, total, len(batch))
    if failed and (verify or failed == len(feeds)):
        raise FeedError("Проверка RSS завершилась с ошибками")
    return sorted(articles, key=lambda article: article.published, reverse=True)


def run_news(articles, state, router, telegram=None, chat_id=None):
    model_calls = posts = 0
    visited = set()
    state.prune()
    for article in articles:
        if model_calls >= MAX_MODEL_PER_RUN or posts >= MAX_POSTS_PER_RUN:
            break
        if telegram is not None and not state.available("post"):
            logging.info("Достигнут дневной лимит отправок Telegram")
            break
        keys = article.keys()
        if visited.intersection(keys) or state.known(keys):
            continue
        visited.update(keys)
        if not state.reserve("model"):
            logging.info("Достигнут дневной лимит Groq")
            break
        model_calls += 1
        try:
            draft = router.rewrite(article)
        except InvalidDraft as exc:
            logging.warning("Черновик отклонён %s — %s", keys[0][:12], exc)
            continue
        if draft is None:
            if telegram is not None:
                state.mark(keys, "filtered")
            continue
        message = render_post(article, draft)
        if telegram is None:
            show_preview(message)
        else:
            if not state.reserve("post", keys):
                logging.info("Достигнут дневной лимит отправок Telegram")
                break
            try:
                telegram.send(chat_id, message)
            except ServiceError as exc:
                if exc.rejected:
                    state.mark(keys, None)
                    logging.warning("Telegram подтвердил отказ %s — %s", keys[0][:12], exc)
                else:
                    logging.warning("Исход отправки %s неизвестен. Автоповтор исключён.",
                                    keys[0][:12])
                raise
            state.mark(keys, "sent")
            logging.info("Публикация подтверждена %s", keys[0][:12])
        posts += 1
    logging.info("Итог — запросов к модели %d, %s %d",
                 model_calls, "постов" if telegram is not None else "черновиков", posts)


def diagnostic_telegram(args):
    test = args.mode == "telegram-test" or args.role == "test"
    token_name = "TEST_TELEGRAM_BOT_TOKEN" if test else "TELEGRAM_BOT_TOKEN"
    if args.mode == "chat-id" and os.environ.get("GITHUB_ACTIONS") == "true":
        raise ValueError("Режим chat-id выводит идентификатор только локально")
    telegram = Telegram(required(token_name))
    if args.mode == "chat-id":
        if args.channel:
            if not re.fullmatch(r"@[A-Za-z0-9_]{5,32}", args.channel):
                raise ValueError("Укажите публичное имя канала вида @username")
            chat = telegram.call("getChat", chat_id=args.channel)
            found = {chat["id"]} if isinstance(chat, dict) and chat.get("type") == "channel" else set()
        else:
            updates = telegram.call("getUpdates", allowed_updates=["channel_post"], limit=100,
                                    timeout=0)
            if not isinstance(updates, list):
                raise ServiceError("Telegram не вернул список обновлений")
            found = {row["channel_post"]["chat"]["id"] for row in updates
                     if row.get("channel_post", {}).get("chat", {}).get("type") == "channel"}
        if not found:
            raise ValueError("Канал не найден. Добавьте бота и вручную опубликуйте запись в канале.")
        for chat_id in sorted(found):
            print(chat_id)
        return
    test_chat = validate_chat_id(required("TEST_TELEGRAM_CHAT_ID"))
    live_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if live_chat and test_chat == validate_chat_id(live_chat):
        raise ValueError("Тестовый и основной каналы должны отличаться")
    telegram.check_channel(test_chat, private=True)
    telegram.send(test_chat, TEST_HTML, silent=True)
    logging.info("Тестовое сообщение доставлено в закрытый канал")


def execute(args):
    mode = args.mode
    if mode == "demo":
        show_preview(render_post(demo_article(), DEMO_DRAFT))
        return
    if mode in {"chat-id", "telegram-test"}:
        diagnostic_telegram(args)
        return
    if mode == "publish":
        raise ValueError("Прямая публикация отключена. Используйте утверждение в личном чате.")
    if mode in {"review-poll", "review-collect"}:
        if os.environ.get("REVIEW_ENABLED", "").lower() != "true":
            raise ValueError("Режим утверждения выключен")
        admin = required("TELEGRAM_ADMIN_ID")
        if not re.fullmatch(r"[1-9][0-9]{4,15}", admin):
            raise ValueError("TELEGRAM_ADMIN_ID должен быть числовым ID пользователя")
        admin_id = int(admin)
        channel_id = validate_chat_id(required("TELEGRAM_CHAT_ID"))
        telegram = Telegram(required("TELEGRAM_BOT_TOKEN"))
        with state_lock(args.state):
            state = State(args.state, os.environ.get("BOT_STATE_PUSH_REF", ""))
            process_updates(telegram, state, admin_id, channel_id)
            if mode == "review-collect":
                feeds = [feed for feed in load_feeds(args.feeds) if feed.enabled]
                if not feeds:
                    raise ValueError("Нет включённых источников")
                router = Groq(required("GROQ_API_KEY"), DEFAULT_MODEL)
                collect_previews(collect(feeds), state, router, telegram, admin_id)
        return

    if mode == "model-test":
        articles = [demo_article()]
    else:
        feeds = load_feeds(args.feeds)
        if mode == "check-feeds":
            if not feeds:
                raise ValueError("В списке нет источников")
            collect(feeds, verify=True)
            return
        feeds = [feed for feed in feeds if feed.enabled]
        if not feeds:
            raise ValueError("В sources.json пока нет разрешённых и включённых источников")
        articles = None

    router = Groq(required("GROQ_API_KEY"), DEFAULT_MODEL)
    telegram, chat_id = None, None
    if mode == "publish":
        chat_id = validate_chat_id(required("TELEGRAM_CHAT_ID"))
        test_chat = os.environ.get("TEST_TELEGRAM_CHAT_ID", "").strip()
        if test_chat and chat_id == validate_chat_id(test_chat):
            raise ValueError("Основной и тестовый каналы должны отличаться")
        telegram = Telegram(required("TELEGRAM_BOT_TOKEN"))
    with state_lock(args.state):
        state = State(args.state, os.environ.get("BOT_STATE_PUSH_REF", ""))
        if mode == "model-test":
            if not state.reserve("model"):
                raise ValueError("Достигнут дневной лимит Groq")
            sample = router.rewrite(articles[0])
            if sample is None:
                raise InvalidDraft("модель отклонила тестовую новость")
            show_preview(render_post(articles[0], sample))
            logging.info("Groq вернул корректный черновик")
            return
        articles = collect(feeds)
        if telegram is not None and articles and state.available("post"):
            telegram.check_channel(chat_id)
        run_news(articles, state, router, telegram, chat_id)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Бот игровых новостей")
    parser.add_argument("--mode", default="demo", choices=(
        "demo", "check-feeds", "model-test", "dry-run", "chat-id", "telegram-test", "publish",
        "review-poll", "review-collect"
    ))
    parser.add_argument("--feeds", type=Path, default=ROOT / "sources.json")
    parser.add_argument("--state", type=Path, default=ROOT / ".local" / "state.json")
    parser.add_argument("--role", choices=("test", "production"), default="test",
                        help="какой токен использовать в режиме chat-id")
    parser.add_argument("--channel", help="публичное @имя канала для режима chat-id")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        execute(args)
    except (StateError, PricingError, InvalidDraft, FeedError, ServiceError) as exc:
        logging.error("%s", exc)
        return 1
    except (TypeError, ValueError, OSError) as exc:
        if type(exc) is ValueError:
            logging.error("%s", exc)
        else:
            logging.error("Не удалось прочитать настройки или записать локальное состояние")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
