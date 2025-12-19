import logging
import logging.handlers as handlers
import os

from utilities.utils import PROJECT_NAME, PROJECT_LOC

log_level = logging.INFO
logger = logging.getLogger(PROJECT_NAME)
logger.setLevel(log_level)
formatter = logging.Formatter(
    "%(asctime)s - %(levelname)-5s [%(filename)s:%(lineno)d] %(message)s",
    "%Y-%m-%d %H:%M:%S",
)

# Ensure logs directory exists
log_dir = os.path.join(PROJECT_LOC, "logger", "logs")
os.makedirs(log_dir, exist_ok=True)

# stream = logging.StreamHandler()
# stream.setLevel(log_level)
# stream.setFormatter(formatter)
# logger.addHandler(stream)

logHandler = handlers.TimedRotatingFileHandler(
    os.path.join(log_dir, f"{PROJECT_NAME}.log"), when="midnight", interval=1
)
logHandler.setLevel(log_level)
logHandler.setFormatter(formatter)
logger.addHandler(logHandler)
