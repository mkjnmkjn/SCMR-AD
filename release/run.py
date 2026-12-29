#!/usr/bin/env python3
"""Unified SCMR-AD experiment entrypoint."""
from pathlib import Path
import argparse
import sys

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path)
    known, remaining = parser.parse_known_args()

    if known.config is None:
        from scmr_ad.runtime import main as runtime_main
        return runtime_main(sys.argv[1:])

    if remaining:
        raise SystemExit(
            "Do not mix --config with legacy runtime arguments"
        )

    from scmr_ad.experiment_config import load_experiment_config
    from scmr_ad.runtime import main as runtime_main

    config_path = known.config
    if not config_path.is_absolute():
        config_path = Path(__file__).resolve().parent / config_path

    runtime_args = load_experiment_config(config_path)
    return runtime_main(runtime_args)


if __name__ == "__main__":
    raise SystemExit(main())
