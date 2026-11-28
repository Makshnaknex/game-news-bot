"""Reading a publisher allowlist and bounded RSS/Atom XML."""

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from xml.etree import ElementTree as ET

from .net import ServiceError, request

MAX_AGE = timedelta(hours=48)
TRACKING = {"fbclid", "gclid", "yclid", "mc_cid", "mc_eid", "ref", "ref_src"}
INJECTION = re.compile(
    r"system\s*(?:prompt|message)|developer\s*message|prompt\s*injection|"
    r"(?:ignore|disregard|override|forget).{0,65}(?:instruction|prompt|rule|message)|"
    r"(?:игнорируй|проигнорируй|забудь|отмени).{0,65}(?:инструкц|промпт|правил|сообщени)|"
    r"(?:reveal|print|выведи|раскрой).{0,65}(?:api[_ -]?key|секрет|токен)|"
    r"\[(?:/?INST|SYSTEM)\]|<\|[^|]{1,40}\|>", re.I,
)


@dataclass(frozen=True)
class Feed:
    id: str
    name: str
    url: str
    article_hosts: tuple[str, ...]
    enabled: bool
    permission: str


@dataclass(frozen=True)
class Article:
    source: Feed
    title: str
    summary: str
    url: str
    guid: str
    published: datetime
    media_url: str = ""
    media_type: str = ""

    def keys(self):
        title = " ".join(re.findall(r"[^\W_]+", self.title.casefold()))
        values = ["url:" + self.url, "title:" + title]
        if self.guid:
            values.append(f"guid:{self.source.id}:{self.guid}")
        return [hashlib.sha256(value.encode()).hexdigest() for value in values]


class FeedError(Exception):
    pass


class NoDtd(ET.TreeBuilder):
    def doctype(self, name, pubid, system):
        raise FeedError("DTD запрещён")


class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1
        elif tag in {"br", "p", "li", "div"} and not self.hidden:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.hidden:
            self.hidden -= 1
        elif tag in {"p", "li", "div"} and not self.hidden:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    return " ".join("".join(
        c for c in text if not unicodedata.category(c).startswith("C") or c.isspace()
    ).split())


def plain(value, limit):
    parser = TextExtractor()
    parser.feed(value[:12_000])
    parser.close()
    return normalize("".join(parser.parts))[:limit].strip()


def canonical(url, hosts):
    if not isinstance(url, str) or len(url) > 1500 or re.search(r"[\s\\\x00-\x1f]", url):
        return None
    try:
        parts = urlsplit(url)
        host = parts.hostname
        if (parts.scheme != "https" or host not in hosts or parts.username is not None
                or parts.port not in {None, 443}):
            return None
        if re.search(r"%(?:0[0-9a-f]|1[0-9a-f]|7f)", parts.path, re.I):
            return None
        pairs = parse_qsl(parts.query, keep_blank_values=True, max_num_fields=40)
    except ValueError:
        return None
    query = urlencode(sorted((k, v) for k, v in pairs
                             if k.lower() not in TRACKING and not k.lower().startswith("utm_")))
    return urlunsplit(("https", host, parts.path or "/", query, ""))


def load_feeds(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list) or len(data) > 8:
        raise ValueError("Укажите до восьми источников")
    feeds = []
    for row in data:
        try:
            feed = Feed(row["id"], row["name"], row["url"], tuple(row["article_hosts"]),
                        row["enabled"], row["permission"])
        except (KeyError, TypeError):
            raise ValueError("Некорректная запись источника") from None
        if (not re.fullmatch(r"[a-z0-9-]{1,40}", feed.id)
                or not feed.name or normalize(feed.name) != feed.name or len(feed.name) > 80
                or type(feed.enabled) is not bool
                or not isinstance(feed.permission, str)
                or (feed.enabled and not feed.permission.strip())
                or not feed.article_hosts
                or not all(re.fullmatch(r"[a-z0-9][a-z0-9.-]+\.[a-z]{2,}", h)
                           for h in feed.article_hosts)
                or not canonical(feed.url, {urlsplit(feed.url).hostname})):
            raise ValueError("Проверьте поля, HTTPS и основание использования источника")
        if any(existing.id == feed.id for existing in feeds):
            raise ValueError("Повторяющийся id источника")
        feeds.append(feed)
    return feeds


def parse_date(value):
    if not value:
        return None
    try:
        try:
            date = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            date = parsedate_to_datetime(value)
        # RFC 2822 "-0000" means UTC with an unspecified original zone.
        if date.tzinfo is None:
            if not value.endswith(" -0000"):
                return None
            date = date.replace(tzinfo=UTC)
        return date.astimezone(UTC)
    except (ValueError, OverflowError, TypeError):
        return None


def parse_feed(data, feed, now):
    try:
        root = ET.fromstring(data, parser=ET.XMLParser(target=NoDtd()))
    except (ET.ParseError, ValueError, LookupError):
        raise FeedError("некорректный XML") from None
    root_name = root.tag.rsplit("}", 1)[-1].lower()
    if root_name == "rss":
        entries = root.findall("./{*}channel/{*}item")
        if root.find("{*}channel") is None:
            raise FeedError("RSS без channel")
    elif root_name in {"feed", "rdf"}:
        entries = [item for item in root if item.tag.rsplit("}", 1)[-1] in {"entry", "item"}]
    else:
        raise FeedError("ожидался RSS или Atom")

    def field(entry, *names):
        for name in names:
            node = entry.find("{*}" + name)
            if node is not None:
                value = "".join(node.itertext()).strip()
                if value:
                    return value
        return ""

    results = []
    for entry in entries[:80]:
        date = parse_date(field(entry, "pubDate", "published", "date", "updated"))
        if date is None or not now - MAX_AGE <= date <= now + timedelta(minutes=10):
            continue
        link = next((node.get("href") or (node.text or "").strip()
                     for node in entry.findall("{*}link")
                     if node.get("rel", "alternate") == "alternate"), "")
        url = canonical(link, feed.article_hosts)
        raw_title = field(entry, "title")[:12_000]
        raw_summary = field(entry, "description", "summary")[:12_000]
        title, summary = plain(raw_title, 240), plain(raw_summary, 900)
        if (url and len(title) >= 8 and not any(
                INJECTION.search(value) for value in (raw_title, raw_summary, title, summary))):
            media_url, media_type = "", ""
            for node in entry.iter():
                tag = node.tag.rsplit("}", 1)[-1].lower()
                mime = node.get("type", "").lower()
                candidate = node.get("url", "")
                kind = "video" if mime.startswith("video/") else "photo" if mime.startswith("image/") else ""
                if tag in {"enclosure", "content", "thumbnail"} and kind and candidate.startswith("https://"):
                    if not media_type or kind == "video":
                        media_url, media_type = candidate, kind
            results.append(Article(feed, title, summary, url, field(entry, "guid", "id")[:800], date,
                                   media_url, media_type))
    return results, len(entries)


def fetch_feed(feed, now):
    try:
        data = request(feed.url, max_bytes=8_000_000)
    except ServiceError as exc:
        raise FeedError(exc.label) from None
    return parse_feed(data, feed, now)
