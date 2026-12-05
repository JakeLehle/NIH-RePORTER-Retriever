"""Chromium launch logic (install on demand, env libraries fallback) with a fake Playwright."""

import sys

import pytest

from nih_reporter import browser


class FakeError(Exception):
    pass


class FakeChromium:
    def __init__(self, errors):
        self.errors = list(errors)   # one entry per launch attempt: None = success, str = error
        self.calls = []

    def launch(self, **kw):
        self.calls.append(kw)
        err = self.errors.pop(0)
        if err:
            raise FakeError(err)
        return "BROWSER"


class FakeP:
    def __init__(self, errors):
        self.chromium = FakeChromium(errors)


@pytest.fixture(autouse=True)
def fake_pw(monkeypatch, tmp_path):
    import playwright.sync_api as api
    monkeypatch.setattr(api, "Error", FakeError)
    monkeypatch.delenv("PLAYWRIGHT_CHROMIUM", raising=False)
    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
    monkeypatch.setattr(browser, "_preinstalled", lambda: None)


def test_browsers_live_inside_the_env():
    path = browser.configure()
    assert str(path).startswith(sys.prefix) and path.name == "playwright-browsers"


def test_installs_on_first_use(monkeypatch):
    installed = []
    monkeypatch.setattr(browser, "install_chromium", lambda: installed.append(1))
    p = FakeP(["Executable doesn't exist at /x/chrome-headless-shell", None])
    assert browser.launch(p) == "BROWSER" and installed == [1]


def test_falls_back_to_env_libraries(monkeypatch):
    p = FakeP(["error while loading shared libraries: libnss3.so: cannot open shared object file", None])
    assert browser.launch(p) == "BROWSER"
    env = p.chromium.calls[-1]["env"]
    assert env["LD_LIBRARY_PATH"].startswith(f"{sys.prefix}/lib")


def test_explicit_binary_and_clear_error(monkeypatch):
    monkeypatch.setenv("PLAYWRIGHT_CHROMIUM", "/my/chrome")
    p = FakeP(["something else broke"])
    with pytest.raises(browser.BrowserError, match="PLAYWRIGHT_CHROMIUM"):
        browser.launch(p)
    assert p.chromium.calls[0]["executable_path"] == "/my/chrome"


def test_no_install_when_disabled(monkeypatch):
    monkeypatch.setattr(browser, "install_chromium", lambda: pytest.fail("should not install"))
    with pytest.raises(browser.BrowserError):
        browser.launch(FakeP(["Executable doesn't exist at /x"]), install=False)


def test_check_sets_browser_folder_before_driver_starts(monkeypatch):
    """Regression (server fix b4f5568): the Node driver reads PLAYWRIGHT_BROWSERS_PATH when
    sync_playwright() starts, so it must be set before that, not later in launch()."""
    import os

    import playwright.sync_api as api

    seen = {}

    class FakeCtx:
        def __enter__(self):
            seen["path"] = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
            raise RuntimeError("stop here")

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(api, "sync_playwright", lambda: FakeCtx())
    with pytest.raises(RuntimeError, match="stop here"):
        browser.check(install=False)
    assert seen["path"] == str(browser.env_browsers_path())
