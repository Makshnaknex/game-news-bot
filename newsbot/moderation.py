"""Private review queue and explicit authorization before channel posts."""

import logging
import re
from html.parser import HTMLParser
from urllib.parse import urlsplit

from .net import ServiceError, request
from .services import InvalidDraft, render_post

MAX_PENDING = 8


def safe_media(url):
    if not isinstance(url, str) or len(url) > 1500 or re.search(r"[\s\\]", url):
        return ""
    try:
        parts = urlsplit(url)
        if (parts.scheme != "https" or not parts.hostname or parts.username is not None
                or parts.port not in {None, 443} or "." not in parts.hostname
                or not re.fullmatch(r"[a-zA-Z0-9.-]+", parts.hostname)
                or re.fullmatch(r"[0-9.]+", parts.hostname)):
            return ""
    except ValueError:
        return ""
    return url


class Metadata(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.video = ""
        self.image = ""

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "meta":
            return
        data = dict(attrs)
        name = (data.get("property") or data.get("name") or "").lower()
        value = safe_media(data.get("content", ""))
        if name in {"og:video", "og:video:url", "og:video:secure_url", "twitter:player:stream"}:
            if urlsplit(value).path.lower().endswith(".mp4"):
                self.video = value
        if name in {"og:image", "og:image:url", "og:image:secure_url", "twitter:image"} and value:
            self.image = value


def find_media(article):
    direct = safe_media(article.media_url)
    if direct and article.media_type == "video" and urlsplit(direct).path.lower().endswith(".mp4"):
        return "video", direct
    image = direct if article.media_type == "photo" else ""
    try:
        page = request(article.url, max_bytes=2_000_000, timeout=10)
        parser = Metadata()
        parser.feed(page.decode("utf-8", errors="replace"))
        if parser.video:
            return "video", parser.video
        if image or parser.image:
            return "photo", image or parser.image
    except (ServiceError, ValueError):
        pass
    return ("photo", image) if image else ("", "")


def send_preview(telegram, admin_id, article, draft):
    text = render_post(article, draft)
    kind, url = find_media(article)
    payload = {"chat_id": admin_id, "parse_mode": "HTML", "disable_notification": True}
    if kind:
        payload.update(caption=text, **{kind: url})
        method = "sendVideo" if kind == "video" else "sendPhoto"
    else:
        payload.update(text=text, link_preview_options={"is_disabled": True})
        method = "sendMessage"
    try:
        result = telegram.call(method, **payload)
    except ServiceError as exc:
        if not kind or not exc.rejected:
            raise
        kind = ""
        result = telegram.call("sendMessage", chat_id=admin_id, text=text, parse_mode="HTML",
                               link_preview_options={"is_disabled": True})
    if not isinstance(result, dict) or type(result.get("message_id")) is not int:
        raise ServiceError("Telegram не подтвердил создание черновика")
    return result["message_id"], bool(kind)


def collect_previews(articles, state, router, telegram, admin_id):
    pending = sum(row.get("status") == "ready" for row in state.data["reviews"].values())
    calls = sent = 0
    visited = set()
    state.prune()
    for article in articles:
        if calls >= 6 or sent >= 2 or pending >= MAX_PENDING:
            break
        keys = article.keys()
        if state.known(keys) or visited.intersection(keys):
            continue
        visited.update(keys)
        if not state.reserve("model"):
            break
        calls += 1
        try:
            draft = router.rewrite(article)
        except InvalidDraft as exc:
            logging.warning("Черновик отклонён: %s", exc)
            continue
        if draft is None:
            state.mark(keys, "filtered")
            continue
        # A failed or interrupted send is not repeated automatically.
        state.mark(keys, "pending")
        message_id, has_media = send_preview(telegram, admin_id, article, draft)
        review_id = keys[0][:20]
        state.data["reviews"][review_id] = {"day": state.day(), "status": "ready",
                                            "message_id": message_id, "keys": keys,
                                            "has_media": has_media}
        state.save()
        keyboard = {"inline_keyboard": [[
            {"text": "✅ Опубликовать", "callback_data": "approve:" + review_id},
            {"text": "⏭ Пропустить", "callback_data": "skip:" + review_id},
        ]]}
        telegram.call("editMessageReplyMarkup", chat_id=admin_id, message_id=message_id,
                      reply_markup=keyboard)
        if not has_media:
            telegram.call("sendMessage", chat_id=admin_id,
                          text="К черновику выше не найдено изображение или видео. "
                               "Ответь на него изображением или MP4-видео, чтобы добавить медиа.")
        sent += 1
        pending += 1
    logging.info("Запросов к модели %d, черновиков отправлено %d", calls, sent)


def process_updates(telegram, state, admin_id, channel_id):
    updates = telegram.call("getUpdates", offset=state.data["offset"], limit=100, timeout=0,
                            allowed_updates=["callback_query", "message"])
    if not isinstance(updates, list):
        raise ServiceError("Telegram не вернул список действий")
    for update in updates:
        update_id = update.get("update_id")
        if type(update_id) is not int:
            continue
        callback = update.get("callback_query") or {}
        message = callback.get("message") or {}
        actor = callback.get("from") or {}
        incoming = update.get("message") or {}
        if (incoming.get("from", {}).get("id") == admin_id
                and incoming.get("chat", {}).get("id") == admin_id):
            reply = incoming.get("reply_to_message") or {}
            photos = incoming.get("photo") or []
            video = incoming.get("video")
            media = video if isinstance(video, dict) else photos[-1] if photos else {}
            kind = "video" if isinstance(video, dict) else "photo"
            limit = 50_000_000 if kind == "video" else 10_000_000
            for review in state.data["reviews"].values():
                if (review.get("status") == "ready" and review.get("message_id") == reply.get("message_id")
                        and isinstance(media.get("file_id"), str)
                        and type(media.get("file_size")) is int and media["file_size"] <= limit):
                    review["media_file_id"] = media["file_id"]
                    review["media_kind"] = kind
                    state.save()
                    telegram.call("sendMessage", chat_id=admin_id,
                                  text="Медиа прикреплено. Нажми «Опубликовать» под черновиком.")
                    break
        data = callback.get("data", "")
        match = re.fullmatch(r"(approve|skip):([a-f0-9]{20})", data) if isinstance(data, str) else None
        if match and actor.get("id") == admin_id and message.get("chat", {}).get("id") == admin_id:
            action, review_id = match.groups()
            review = state.data["reviews"].get(review_id)
            if review and review.get("status") == "ready" and review.get("message_id") == message.get("message_id"):
                if action == "skip":
                    review["status"] = "skipped"
                    state.save()
                elif not review.get("has_media") and not review.get("media_file_id"):
                    telegram.call("sendMessage", chat_id=admin_id,
                                  text="К черновику нужно добавить изображение или видео ответом на сообщение.")
                elif state.available("post"):
                    # Persist intent before the irreversible API call. Ambiguous failures do not retry.
                    review["status"] = "publishing"
                    if not state.reserve("post"):
                        raise ServiceError("Достигнут лимит публикаций")
                    if review.get("media_file_id"):
                        text = message.get("caption", message.get("text", ""))
                        entities = message.get("caption_entities", message.get("entities", []))
                        kind = review["media_kind"]
                        method = "sendVideo" if kind == "video" else "sendPhoto"
                        result = telegram.call(method, chat_id=channel_id,
                                               **{kind: review["media_file_id"]}, caption=text,
                                               caption_entities=entities, allow_paid_broadcast=False)
                        result_id = result.get("message_id") if isinstance(result, dict) else None
                    else:
                        result = telegram.call("copyMessage", chat_id=channel_id, from_chat_id=admin_id,
                                               message_id=review["message_id"], allow_paid_broadcast=False)
                        result_id = result.get("message_id") if isinstance(result, dict) else None
                    if type(result_id) is not int or result_id <= 0:
                        raise ServiceError("Telegram не подтвердил публикацию")
                    review["status"] = "published"
                    state.save()
                if review["status"] != "ready":
                    try:
                        telegram.call("editMessageReplyMarkup", chat_id=admin_id,
                                      message_id=review["message_id"], reply_markup={"inline_keyboard": []})
                    except ServiceError:
                        pass
        if callback.get("id"):
            try:
                telegram.call("answerCallbackQuery", callback_query_id=callback["id"])
            except ServiceError:
                pass
        state.data["offset"] = update_id + 1
        state.save()
