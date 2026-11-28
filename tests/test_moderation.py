import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from newsbot.__main__ import demo_article, DEMO_DRAFT
from newsbot.moderation import collect_previews, find_media, process_updates
from newsbot.net import ServiceError
from newsbot.state import State


class ModerationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "state.json"
        self.admin = 123456789
        self.channel = -1001234567890
        self.article = demo_article()
        self.router = Mock()
        self.router.rewrite.return_value = DEMO_DRAFT
        self.bot = Mock()

    def state(self):
        return State(self.path, sleep=lambda _: None)

    def create_preview(self):
        self.bot.call.side_effect = [{"message_id": 77}, True]
        with patch("newsbot.moderation.find_media", return_value=("photo", "https://example.org/a.jpg")):
            collect_previews([self.article], self.state(), self.router, self.bot, self.admin)
        self.bot.reset_mock(side_effect=True)
        return self.article.keys()[0][:20]

    def update(self, review_id, actor=None, action="approve"):
        return {"update_id": 8, "callback_query": {
            "id": "fake", "from": {"id": self.admin if actor is None else actor},
            "message": {"message_id": 77, "chat": {"id": self.admin}},
            "data": f"{action}:{review_id}"}}

    def test_preview_has_picture_and_only_authorized_approval_publishes(self):
        review_id = self.create_preview()
        self.bot.call.side_effect = [[self.update(review_id, actor=999)], True]
        process_updates(self.bot, self.state(), self.admin, self.channel)
        self.assertFalse(any(call.args[0] == "copyMessage" for call in self.bot.call.call_args_list))
        self.bot.reset_mock(side_effect=True)
        update = self.update(review_id)
        update["update_id"] = 9
        self.bot.call.side_effect = [[update], {"message_id": 5}, True, True]
        process_updates(self.bot, self.state(), self.admin, self.channel)
        calls = [call for call in self.bot.call.call_args_list if call.args[0] == "copyMessage"]
        self.assertEqual(1, len(calls))
        self.assertEqual(self.channel, calls[0].kwargs["chat_id"])
        self.assertEqual("published", self.state().data["reviews"][review_id]["status"])

    def test_ambiguous_failure_does_not_publish_twice(self):
        review_id = self.create_preview()
        self.bot.call.side_effect = [[self.update(review_id)], ServiceError("timeout")]
        with self.assertRaises(ServiceError):
            process_updates(self.bot, self.state(), self.admin, self.channel)
        self.assertEqual("publishing", self.state().data["reviews"][review_id]["status"])
        self.bot.reset_mock(side_effect=True)
        self.bot.call.side_effect = [[self.update(review_id)], True]
        process_updates(self.bot, self.state(), self.admin, self.channel)
        self.assertFalse(any(call.args[0] == "copyMessage" for call in self.bot.call.call_args_list))

    def test_skip_never_publishes(self):
        review_id = self.create_preview()
        self.bot.call.side_effect = [[self.update(review_id, action="skip")], True, True]
        process_updates(self.bot, self.state(), self.admin, self.channel)
        self.assertEqual("skipped", self.state().data["reviews"][review_id]["status"])
        self.assertFalse(any(call.args[0] == "copyMessage" for call in self.bot.call.call_args_list))

    def test_manual_video_reply_then_approval_sends_video(self):
        review_id = self.create_preview()
        incoming = {"update_id": 8, "message": {
            "chat": {"id": self.admin}, "from": {"id": self.admin},
            "reply_to_message": {"message_id": 77},
            "video": {"file_id": "video-id", "file_size": 1000}}}
        self.bot.call.side_effect = [[incoming], True]
        process_updates(self.bot, self.state(), self.admin, self.channel)
        update = self.update(review_id)
        update["update_id"] = 9
        update["callback_query"]["message"]["caption"] = "Новость"
        self.bot.reset_mock(side_effect=True)
        self.bot.call.side_effect = [[update], {"message_id": 3}, True, True]
        process_updates(self.bot, self.state(), self.admin, self.channel)
        video_call = next(call for call in self.bot.call.call_args_list if call.args[0] == "sendVideo")
        self.assertEqual("video-id", video_call.kwargs["video"])
        self.assertEqual("Новость", video_call.kwargs["caption"])

    def test_direct_video_selected_before_photo(self):
        article = demo_article()
        from dataclasses import replace
        article = replace(article, media_type="video", media_url="https://example.org/trailer.mp4")
        with patch("newsbot.moderation.request") as network:
            self.assertEqual(("video", "https://example.org/trailer.mp4"), find_media(article))
            network.assert_not_called()

    def test_no_media_requires_attachment_before_publishing(self):
        self.bot.call.side_effect = [{"message_id": 77}, True, True]
        with patch("newsbot.moderation.find_media", return_value=("", "")):
            collect_previews([self.article], self.state(), self.router, self.bot, self.admin)
        review_id = self.article.keys()[0][:20]
        self.bot.reset_mock(side_effect=True)
        self.bot.call.side_effect = [[self.update(review_id)], True, True]
        process_updates(self.bot, self.state(), self.admin, self.channel)
        self.assertEqual("ready", self.state().data["reviews"][review_id]["status"])
        self.assertFalse(any(call.args[0] == "copyMessage" for call in self.bot.call.call_args_list))
