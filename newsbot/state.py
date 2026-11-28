"""Durable reservations before external side effects."""

import json
import os
import re
import subprocess
import tempfile
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

MODEL_PER_DAY = 40
POSTS_PER_DAY = 8
MODEL_INTERVAL = 3.2
POST_INTERVAL = 1.2
GIT_STATE = Path("state/bot.json")


class StateError(Exception):
    pass


def empty_state():
    return {"version": 1, "seen": {}, "days": {}, "last_model": 0, "last_post": 0,
            "reviews": {}, "offset": 0}


def read_state(path, required):
    if not path.exists() and not required:
        return empty_state()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "reviews" not in data and "offset" not in data:
            data.update(reviews={}, offset=0)
        if not isinstance(data, dict) or set(data) != set(empty_state()) or data["version"] != 1:
            raise ValueError
        if type(data["offset"]) is not int or data["offset"] < 0 or not isinstance(data["reviews"], dict):
            raise ValueError
        if any(type(data[field]) is not int or data[field] < 0
               for field in ("last_model", "last_post")):
            raise ValueError
        for key, values in data["seen"].items():
            day, status = values
            datetime.strptime(day, "%Y-%m-%d")
            if not re.fullmatch(r"[0-9a-f]{64}", key) or status not in {
                "pending", "sent", "filtered"
            }:
                raise ValueError
        for day, counts in data["days"].items():
            datetime.strptime(day, "%Y-%m-%d")
            if set(counts) != {"model", "post"} or any(
                type(value) is not int or value < 0 for value in counts.values()
            ):
                raise ValueError
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        raise StateError("Состояние отсутствует или повреждено. Восстановите его из Git.") from None
    return data


def push_state(ref):
    if not ref.startswith("refs/heads/"):
        raise StateError("Сохранять состояние можно только в указанную ветку")
    env = os.environ.copy()
    for secret in ("GROQ_API_KEY", "TELEGRAM_BOT_TOKEN", "TEST_TELEGRAM_BOT_TOKEN"):
        env.pop(secret, None)
    env.update(GIT_TERMINAL_PROMPT="0", GIT_AUTHOR_NAME="github-actions[bot]",
               GIT_COMMITTER_NAME="github-actions[bot]",
               GIT_AUTHOR_EMAIL="41898282+github-actions[bot]@users.noreply.github.com",
               GIT_COMMITTER_EMAIL="41898282+github-actions[bot]@users.noreply.github.com")
    commands = [
        ["git", "check-ref-format", ref],
        ["git", "commit", "--only", "-m", "Обновить состояние новостного бота",
         "--", GIT_STATE.as_posix()],
        ["git", "push", "origin", "HEAD:" + ref],
    ]
    for command in commands:
        try:
            subprocess.run(command, env=env, check=True, timeout=35, capture_output=True)
        except (OSError, subprocess.SubprocessError):
            raise StateError("Git не подтвердил сохранение состояния. Проверьте права записи "
                             "и актуальность ветки. Запустите новый workflow.") from None


@contextmanager
def state_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise StateError("Другой процесс уже использует это состояние") from None
        yield


class State:
    def __init__(self, path, git_ref="", *, clock=time.time, sleep=time.sleep):
        self.path = path
        self.git_ref = git_ref
        if git_ref and path.resolve() != GIT_STATE.resolve():
            raise StateError("В Git используется только state/bot.json")
        self.data = read_state(path, required=bool(git_ref))
        self.clock = clock
        self.sleep = sleep

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=self.path.parent, delete=False
        ) as temporary:
            temp_path = Path(temporary.name)
            json.dump(self.data, temporary, indent=2, sort_keys=True)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        try:
            os.replace(temp_path, self.path)
        finally:
            temp_path.unlink(missing_ok=True)
        if self.git_ref:
            push_state(self.git_ref)

    def day(self):
        return datetime.fromtimestamp(self.clock(), UTC).date().isoformat()

    def prune(self):
        today = datetime.fromtimestamp(self.clock(), UTC).date()
        keep_seen = (today - timedelta(days=45)).isoformat()
        keep_days = (today - timedelta(days=7)).isoformat()
        self.data["seen"] = {key: value for key, value in self.data["seen"].items()
                             if value[0] >= keep_seen}
        self.data["days"] = {day: counts for day, counts in self.data["days"].items()
                             if day >= keep_days}
        self.data["reviews"] = {key: value for key, value in self.data["reviews"].items()
                                if value.get("day", "") >= keep_seen}

    def known(self, keys):
        return any(key in self.data["seen"] for key in keys)

    def mark(self, keys, status):
        if status is None:
            for key in keys:
                self.data["seen"].pop(key, None)
        else:
            for key in keys:
                self.data["seen"][key] = [self.day(), status]
        self.save()

    def available(self, kind):
        limit = MODEL_PER_DAY if kind == "model" else POSTS_PER_DAY
        return self.data["days"].get(self.day(), {}).get(kind, 0) < limit

    def reserve(self, kind, keys=()):
        if not self.available(kind):
            return False
        interval = MODEL_INTERVAL if kind == "model" else POST_INTERVAL
        last = self.data[f"last_{kind}"] / 1000
        now = self.clock()
        if last - now > 0.25:
            raise StateError("Часы машины отстают от сохранённой отметки времени")
        delay = interval + (last - now)
        if delay > 0:
            self.sleep(delay)
        if not self.available(kind):
            return False
        day = self.day()
        counts = self.data["days"].setdefault(day, {"model": 0, "post": 0})
        counts[kind] += 1
        self.data[f"last_{kind}"] = int(self.clock() * 1000)
        if keys:
            for key in keys:
                self.data["seen"][key] = [day, "pending"]
        self.save()
        return True
