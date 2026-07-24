"""Unit tests for ``symbolicregression/logger.py``."""

import logging

from symbolicregression.logger import LogFormatter, create_logger


def make_record(msg, level=logging.INFO):
    return logging.LogRecord(
        name="test",
        level=level,
        pathname=__file__,
        lineno=1,
        msg=msg,
        args=(),
        exc_info=None,
    )


class TestLogFormatter:
    def test_format_includes_level_and_message(self):
        fmt = LogFormatter()
        out = fmt.format(make_record("hello", logging.WARNING))
        assert "WARNING" in out
        assert out.endswith("hello")

    def test_empty_message_returns_empty_string(self):
        fmt = LogFormatter()
        assert fmt.format(make_record("")) == ""

    def test_multiline_message_is_indented(self):
        fmt = LogFormatter()
        out = fmt.format(make_record("line1\nline2"))
        # Newline is padded so continuation lines align under the message.
        assert "\n" in out
        assert "line1" in out and "line2" in out
        continuation = out.split("\n", 1)[1]
        assert continuation.startswith(" ")


class TestCreateLogger:
    def test_writes_to_file(self, tmp_path):
        log_path = tmp_path / "train.log"
        logger = create_logger(str(log_path), rank=0)
        logger.info("a message")
        for handler in logger.handlers:
            handler.flush()
        assert log_path.exists()
        assert "a message" in log_path.read_text()

    def test_rank_suffix_appended_to_filename(self, tmp_path):
        log_path = tmp_path / "train.log"
        logger = create_logger(str(log_path), rank=2)
        logger.info("ranked")
        for handler in logger.handlers:
            handler.flush()
        assert (tmp_path / "train.log-2").exists()

    def test_none_filepath_only_console_handler(self):
        logger = create_logger(None, rank=0)
        assert all(
            not isinstance(h, logging.FileHandler) for h in logger.handlers
        )
        assert any(
            isinstance(h, logging.StreamHandler) for h in logger.handlers
        )

    def test_reset_time_attached_and_callable(self, tmp_path):
        logger = create_logger(str(tmp_path / "t.log"), rank=0)
        assert callable(logger.reset_time)
        logger.reset_time()  # should not raise
