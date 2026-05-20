"""Suppress noisy third-party warnings and HTTP logs at startup."""

import logging
import os
import warnings


def configure() -> None:
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    warnings.filterwarnings("ignore", category=FutureWarning, module=r"torch\..*")
    warnings.filterwarnings("ignore", category=UserWarning, module=r"torch\..*")
    warnings.filterwarnings("ignore", message=".*dropout option adds dropout.*")
    warnings.filterwarnings("ignore", message=".*weight_norm.*deprecated.*")
    warnings.filterwarnings("ignore", message=".*generation flags are not valid.*")
    warnings.filterwarnings("ignore", message=".*words count mismatch.*")
    warnings.filterwarnings("ignore", message=".*unauthenticated requests to the HF Hub.*")

    for name in (
        "httpx",
        "httpcore",
        "cerebras",
        "cerebras.cloud.sdk",
        "transformers",
        "openai",
        "huggingface_hub",
        "phonemizer",
    ):
        logging.getLogger(name).setLevel(
            logging.ERROR if name == "phonemizer" else logging.WARNING
        )


configure()
