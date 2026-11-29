"""Experiment foundation command line."""
import argparse
import logging
from pathlib import Path

from .common.artifacts import ArtifactStore
from .common.config import load_config
from .common.dataset import load_dataset
from .common.logging import configure_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "validate-inputs"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--dataset", type=Path, required=True)
        if name == "smoke":
            command.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("validate-run")
    verify.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    configure_logging(args.verbose)
    logger = logging.getLogger(__name__)
    try:
        if args.command == "smoke":
            from .smoke import run_smoke

            run_smoke(args.config, args.dataset, args.output)
            logger.info("Executed · synthetic only | contract smoke passed")
        elif args.command == "validate-inputs":
            config = load_config(args.config)
            dataset = load_dataset(args.dataset)
            if config.dataset_version != dataset.version:
                raise ValueError("configuration and dataset versions differ")
            logger.info("Validated %d prompts across both splits", len(dataset.prompts))
        else:
            from .common.validation import validate_chain

            validate_chain(ArtifactStore(args.output))
            logger.info("Artifact chain validated")
    except (OSError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
