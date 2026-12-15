"""Event tags (loop, phase) in events.jsonl: the run's step for the main
thread and the executor's workers, a thread's own tags for work running in
the background of the loop (the external property validation)."""

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from alomancy.utils import logging_config


def _events(tmp_path, emit) -> list[dict]:
    path = tmp_path / "events.jsonl"
    handler = logging_config.JsonlEventHandler(path)
    logger = logging.getLogger("alomancy.test_event_tags")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        emit(logger)
    finally:
        logger.removeHandler(handler)
        logging_config.set_current_loop(None)
        logging_config.set_current_phase(None)
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.unit
def test_background_thread_events_carry_their_own_tags(tmp_path):
    def emit(logger):
        logging_config.set_current_loop(4)
        logging_config.set_current_phase("high_accuracy_evaluation")

        def background():
            logging_config.tag_thread(3, "external_property_validation")
            logger.info("x", extra={"event": "background"})
            # The executor's workers take their submitter's tags.
            with ThreadPoolExecutor(
                max_workers=1,
                initializer=logging_config.inherit_thread_tags,
                initargs=(logging_config.thread_tags(),),
            ) as pool:
                pool.submit(
                    lambda: logger.info("y", extra={"event": "worker"})
                ).result()

        thread = threading.Thread(target=background)
        thread.start()
        thread.join()
        logger.info("z", extra={"event": "main"})
        # A pool started from the main thread keeps the run's tags.
        with ThreadPoolExecutor(
            max_workers=1,
            initializer=logging_config.inherit_thread_tags,
            initargs=(logging_config.thread_tags(),),
        ) as pool:
            pool.submit(
                lambda: logger.info("w", extra={"event": "main_worker"})
            ).result()

    tags = {e["event"]: (e["loop"], e["phase"]) for e in _events(tmp_path, emit)}
    assert tags == {
        "background": (3, "external_property_validation"),
        "worker": (3, "external_property_validation"),
        "main": (4, "high_accuracy_evaluation"),
        "main_worker": (4, "high_accuracy_evaluation"),
    }
