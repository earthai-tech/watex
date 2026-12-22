import os

import pytest

# The tests run without a screen, also on a server.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from sbc.app import make_app  # noqa: E402
from sbc.window import MainWindow  # noqa: E402


@pytest.fixture(scope="session")
def app():
    return make_app()


@pytest.fixture
def window(app, caplog):
    found = MainWindow(remember=False)
    found.errors = []
    found.complain = found.errors.append
    found.confirm = lambda text: True
    found.show()
    yield found
    if found.worker is not None:
        found.worker.stop()
        found.worker.wait()
    found.project.changed = False
    found.close()
    # A figure that fails only writes in the log.
    failed = [r for r in caplog.records if r.name == "sbc"]
    assert not [r.getMessage() for r in failed if r.levelno >= 40]
