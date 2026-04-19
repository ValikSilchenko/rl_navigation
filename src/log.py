import logging

def setup_logging(level=logging.INFO):
    logging.basicConfig(
        format="{asctime} [{levelname}] [{name}] {message}",
        style='{',
        datefmt="%Y-%m-%d %H:%M:%S",
        level=level,
    )