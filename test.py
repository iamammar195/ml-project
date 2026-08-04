from src.logger import get_logger

logger= get_logger(__name__)
logger.info("Logging is being done")
logger.error("This is an error message")
logger.warning("This is a warning message")