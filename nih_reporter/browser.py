"""Headless Chromium for rendering cards, kept inside the active (conda) environment.

- Playwright (the Python package, from conda-forge) drives the browser.
- The browser binary is downloaded by Playwright into
  ``{sys.prefix}/share/playwright-browsers`` (PLAYWRIGHT_BROWSERS_PATH), i.e. inside
  the conda env, so removing the env removes the browser too. This happens
  automatically on first use, or up front with ``nih-reporter setup``.
- If Chromium can't start because a shared library is missing on the host, the
  launch is retried with the env's own libraries (``{sys.prefix}/lib``; the conda
  environment.yml installs nss, atk, libgbm, ... for this).

Order of preference for the browser:
  1. $PLAYWRIGHT_CHROMIUM (an explicit Chrome/Chromium binary)
  2. Playwright's browser in PLAYWRIGHT_BROWSERS_PATH (installed on demand)
  3. a preinstalled /opt/pw-browsers build (some containers), if the download fails
"""

from __future__ import annotations

import glob
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

MISSING_EXE = ("executable doesn't exist", "looks like playwright", "please run the following command")
MISSING_LIBS = ("shared libraries", "missing dependencies", "host system is missing", "error while loading")


class BrowserError(RuntimeError):
    pass


def env_browsers_path() -> Path:
    return Path(sys.prefix) / "share" / "playwright-browsers"


def configure() -> Path:
    """Point Playwright at the env's browser folder (unless the user chose one)."""
    path = Path(os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(env_browsers_path())))
    return path


def install_chromium() -> None:
    """Download Playwright's headless Chromium into PLAYWRIGHT_BROWSERS_PATH."""
    path = configure()
    log.info("Installing headless Chromium for Playwright into %s (one-time download)", path)
    for args in (["install", "--only-shell", "chromium"], ["install", "chromium"]):
        res = subprocess.run([sys.executable, "-m", "playwright", *args], capture_output=True, text=True)
        if res.returncode == 0:
            return
        last = (res.stderr or res.stdout)[-800:]
    raise BrowserError(f"Could not download Chromium with Playwright into {path}:\n{last}")


def _preinstalled() -> str | None:
    found = sorted(glob.glob("/opt/pw-browsers/chromium-*/chrome-linux*/chrome"))
    return found[-1] if found else None


def launch(p: Any, install: bool = True):
    """Launch headless Chromium with a sync_playwright() handle ``p``."""
    from playwright.sync_api import Error as PWError

    configure()
    explicit = os.environ.get("PLAYWRIGHT_CHROMIUM")
    kwargs: dict[str, Any] = {"executable_path": explicit} if explicit else {}

    def _try(kw):
        try:
            return p.chromium.launch(**kw), None
        except PWError as err:
            return None, str(err)

    browser, err = _try(kwargs)
    if browser:
        return browser
    low = err.lower()
    if not explicit and any(m in low for m in MISSING_EXE):
        downloaded = False
        if install:
            try:
                install_chromium()
                downloaded = True
            except BrowserError as e:
                log.warning("%s", e)
        if downloaded:
            browser, err = _try(kwargs)
        if not browser and _preinstalled():
            kwargs = {"executable_path": _preinstalled()}
            browser, err = _try(kwargs)
        if browser:
            return browser
        low = (err or "").lower()
    if any(m in low for m in MISSING_LIBS):
        lib = str(Path(sys.prefix) / "lib")
        env = dict(os.environ, LD_LIBRARY_PATH=lib + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
        browser, err2 = _try({**kwargs, "env": env})
        if browser:
            log.info("Chromium started using the conda env's libraries (%s)", lib)
            return browser
        err = err2 or err
    raise BrowserError(
        "Could not start headless Chromium.\n"
        f"{(err or '')[:1500]}\n"
        "Fixes: rebuild the conda env from environment.yml (it includes Chromium's libraries), "
        "then run `nih-reporter setup`; or set PLAYWRIGHT_CHROMIUM to a working Chrome/Chromium binary."
    )


def check(install: bool = True) -> dict[str, str]:
    """Start Chromium once (installing it if needed) and render a test page."""
    # Point Playwright at the env's browser folder BEFORE the Node driver is
    # spawned. The driver is created at sync_playwright() entry and inherits
    # os.environ at that moment; if PLAYWRIGHT_BROWSERS_PATH is not set yet, it
    # falls back to ~/.cache and cannot find the binary that install_chromium()
    # (a later subprocess) puts into the env. Idempotent (os.environ.setdefault).
    configure()
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as err:
        raise BrowserError("Playwright is not installed in this environment "
                           "(conda install -c conda-forge playwright).") from err
    with sync_playwright() as p:
        browser = launch(p, install=install)
        page = browser.new_page(viewport={"width": 200, "height": 100})
        page.set_content("<p style='font-family:sans-serif'>ok</p>")
        page.screenshot()
        info = {"browser_version": browser.version, "browsers_path": os.environ["PLAYWRIGHT_BROWSERS_PATH"],
                "executable": os.environ.get("PLAYWRIGHT_CHROMIUM") or "playwright-managed"}
        browser.close()
    return info
