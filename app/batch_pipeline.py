#!/usr/bin/env python3
"""Anonymize the free text of a dataset for SKALD (the Docker ENTRYPOINT).

    python app/batch_pipeline.py --config <config.json or directory> [--root <dir>]

Two modes, chosen by the config:
  table (default)  redacts the configured columns of a CSV / Excel / JSON table and
                   writes the staged CSV plus an audit JSON   (anonymizer/jobs/table.py)
  FHIR             when the config has fhir_bundle (true or an enabled object):
                   redacts the free-text paths of FHIR Bundles and writes each bundle
                   back as JSON under its own name, plus an audit JSON and an
                   artifact manifest                          (anonymizer/jobs/fhir_bundle.py)
See anonymizer/__init__.py for the whole flow.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from anonymizer.config import BatchError, load_config_file, resolve_config_file  # noqa: E402
from anonymizer.jobs import fhir_bundle, table  # noqa: E402


def run(config: str, root: str | None = None) -> dict:
    """Run the job the config asks for: the FHIR job or the table job."""
    config_file = resolve_config_file(Path(config).resolve())
    job = fhir_bundle if fhir_bundle.is_fhir_config(load_config_file(config_file)) else table
    return job.run(config, root)


def main() -> int:
    """Command line: --config <file or directory> [--root <dir>]. Exit code 1 on BatchError."""
    parser = argparse.ArgumentParser(description="Config-driven dataset free-text anonymization")
    parser.add_argument("--config", required=True, help="Path to the JSON configuration file, or a directory to scan for one")
    parser.add_argument("--root", default=None, help="Base directory for relative paths")
    args = parser.parse_args()
    try:
        run(args.config, args.root)
    except BatchError as exc:
        print(f"[Batch][ERROR] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
