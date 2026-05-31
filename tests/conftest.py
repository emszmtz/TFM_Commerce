"""Fixtures compartidas (ambito de sesion) para los tests del pipeline."""
import pytest

from tgflow.config import Config
from tgflow.data.ais import simulate
from tgflow.data.gravity import build_panel
from tgflow.graph.dataset import build_dataloaders
from tgflow.graph.temporal import build_graph


@pytest.fixture(scope="session")
def cfg():
    c = Config.load()
    c.train["epochs"] = 3          # tests rapidos
    return c


@pytest.fixture(scope="session")
def panel(cfg):
    return build_panel(cfg)


@pytest.fixture(scope="session")
def md(cfg, panel):
    return simulate(cfg, panel)


@pytest.fixture(scope="session")
def gt(cfg, panel, md):
    return build_graph(cfg, panel, md)


@pytest.fixture(scope="session")
def bundle(cfg, gt):
    return build_dataloaders(cfg, gt)
