#!/usr/bin/env python
"""06 - Regenera el informe HTML y las figuras a partir de los artefactos en disco."""
from tgflow.cli import _cmd_report
from tgflow.config import Config

if __name__ == "__main__":
    _cmd_report(Config.load())
