import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import telegram_notifier
from telegram_notifier import (
    _split_telegram_text,
    _telegram_error_detail,
    send_telegram_message,
)


class TelegramChunkTests(unittest.TestCase):
    def test_split_keeps_short_message_whole(self) -> None:
        self.assertEqual(_split_telegram_text("hello", limit=20), ["hello"])

    def test_split_breaks_on_newlines(self) -> None:
        text = "aaa\n" + ("b" * 10) + "\nccc"
        chunks = _split_telegram_text(text, limit=12)
        self.assertTrue(all(len(chunk) <= 12 for chunk in chunks))
        self.assertEqual("\n".join(chunks), text)


class TelegramErrorDetailTests(unittest.TestCase):
    def test_http_error_uses_telegram_description(self) -> None:
        body = json.dumps(
            {"ok": False, "error_code": 400, "description": "message is too long"}
        ).encode("utf-8")
        exc = HTTPError(
            "https://api.telegram.org/botx/sendMessage",
            400,
            "Bad Request",
            hdrs=None,
            fp=io.BytesIO(body),
        )
        self.assertEqual(_telegram_error_detail(exc), "message is too long")


class TelegramSendTests(unittest.TestCase):
    @patch.object(telegram_notifier, "TELEGRAM_ENABLED", True)
    @patch.object(telegram_notifier, "TELEGRAM_BOT_TOKEN", "token")
    @patch.object(telegram_notifier, "TELEGRAM_CHAT_ID", "123")
    @patch.object(telegram_notifier, "urlopen")
    def test_send_splits_long_text_into_multiple_posts(self, mock_urlopen) -> None:
        class _Resp:
            def read(self) -> bytes:
                return b'{"ok": true}'

            def __enter__(self):
                return self

            def __exit__(self, *args) -> None:
                return None

        mock_urlopen.return_value = _Resp()
        long_text = "\n".join("x" * 80 for _ in range(80))
        ok, detail = send_telegram_message(long_text)
        self.assertTrue(ok)
        self.assertEqual(detail, "ok")
        self.assertGreater(mock_urlopen.call_count, 1)

    @patch.object(telegram_notifier, "TELEGRAM_ENABLED", True)
    @patch.object(telegram_notifier, "TELEGRAM_BOT_TOKEN", "token")
    @patch.object(telegram_notifier, "TELEGRAM_CHAT_ID", "123")
    @patch.object(telegram_notifier, "urlopen")
    def test_send_surfaces_http_error_description(self, mock_urlopen) -> None:
        body = json.dumps(
            {"ok": False, "error_code": 400, "description": "chat not found"}
        ).encode("utf-8")
        mock_urlopen.side_effect = HTTPError(
            "https://api.telegram.org/botx/sendMessage",
            400,
            "Bad Request",
            hdrs=None,
            fp=io.BytesIO(body),
        )
        ok, detail = send_telegram_message("ping")
        self.assertFalse(ok)
        self.assertEqual(detail, "chat not found")


if __name__ == "__main__":
    unittest.main()
