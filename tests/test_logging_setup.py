"""Unit tests for central Log4j-style logging setup."""

import logging

from mlbodytracking import logging_setup


def test_setup_logging_writes_app_and_error_logs(tmp_path):
    # Reset module flag for isolated test
    root = logging.getLogger()
    orig_handlers = list(root.handlers)
    orig_flag = logging_setup._CONFIGURED
    try:
        logging_setup._CONFIGURED = False
        app_log = logging_setup.setup_logging(log_dir=tmp_path, level="INFO", install_hooks=False)
        err_log = tmp_path / "error.log"
        logger = logging.getLogger("mlbodytracking.test_unit")
        logger.info("hello info event")
        logger.warning("hello warning event")
        try:
            1 / 0
        except ZeroDivisionError:
            logger.exception("boom error event")

        for h in root.handlers:
            h.flush()

        app_txt = app_log.read_text(encoding="utf-8")
        err_txt = err_log.read_text(encoding="utf-8")

        assert "INFO" in app_txt
        assert "hello info event" in app_txt
        assert "hello warning event" in app_txt
        assert "boom error event" in app_txt
        assert "ZeroDivisionError" in app_txt
        assert "test_logging_setup.py" in app_txt

        assert "hello info event" not in err_txt
        assert "hello warning event" in err_txt
        assert "boom error event" in err_txt
        assert "ZeroDivisionError" in err_txt
    finally:
        for h in list(root.handlers):
            if h not in orig_handlers:
                h.close()
                root.removeHandler(h)
        for h in orig_handlers:
            if h not in root.handlers:
                root.addHandler(h)
        logging_setup._CONFIGURED = orig_flag
