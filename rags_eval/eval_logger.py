import logging
import sys


def _create_logger() -> logging.Logger:
    _logger = logging.getLogger("rags_eval")

    if _logger.handlers:
        return _logger

    _logger.setLevel(logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)

    _logger.addHandler(handler)
    _logger.propagate = False

    return _logger


eval_logger = _create_logger()


def set_log_level(level: int | str):
    """设置日志级别

    Args:
        level: 日志级别，如 logging.DEBUG, logging.INFO, "DEBUG", "INFO"
    """
    logger.setLevel(level)
    for handler in logger.handlers:
        handler.setLevel(level)


def set_quiet():
    """静默模式，只输出 WARNING 及以上"""
    set_log_level(logging.WARNING)


def set_verbose():
    """详细模式，输出 DEBUG 及以上"""
    set_log_level(logging.DEBUG)
