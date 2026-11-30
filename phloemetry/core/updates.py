"""Check GitHub for a newer release of Phloemetry.

The build workflow publishes every tagged version as a GitHub Release with one
installer per platform. This module asks the GitHub API for the latest release,
compares its tag with the running version and picks the installer that fits
this computer. It does not download or install anything: the GUI hands the
installer's address to the web browser, so the download goes through the
browser and the operating system's own checks (Gatekeeper, SmartScreen).

Everything here is headless and uses only the standard library, so it is
testable without a network: :func:`check` takes the fetch function as an
argument.

What leaves the computer: one HTTPS request to ``api.github.com`` for the
public release record of this project. It carries no data about the user or
their images; GitHub sees the IP address and the ``Phloemetry/<version>``
user agent, as it would for any visitor. The automatic check can be switched
off (preference ``update_check_enabled``) and runs at most once a day.
"""

from __future__ import annotations

import datetime as _dt
import json
import platform
import re
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Optional

from ..version import __version__
from . import appconfig

#: The GitHub repository the releases are published in. It must be readable
#: without signing in: the app asks anonymously, and GitHub answers "not found"
#: for a private repository exactly as it does for one with no releases. If the
#: source stays private, point this at a public repository that holds only the
#: release files (see docs/PACKAGING.md, "Update check").
REPO = "dnaboagye/phloemetry"
LATEST_URL = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES_PAGE = f"https://github.com/{REPO}/releases"
#: Addresses taken from the API reply are only ever opened if they start here.
_TRUSTED_PREFIX = f"https://github.com/{REPO}/"

TIMEOUT_S = 6.0
MAX_REPLY_BYTES = 1_000_000
CHECK_INTERVAL = _dt.timedelta(hours=24)

PREF_ENABLED = "update_check_enabled"
PREF_LAST_CHECKED = "update_last_checked"
PREF_SKIPPED = "update_skipped_version"


class UpdateError(RuntimeError):
    """The check could not be completed (offline, GitHub unreachable, bad reply)."""


@dataclass
class Asset:
    name: str
    url: str
    size: int = 0
    sha256: str = ""


@dataclass
class ReleaseInfo:
    version: tuple[int, ...]
    tag: str
    url: str = RELEASES_PAGE
    notes: str = ""
    published: str = ""
    assets: list[Asset] = field(default_factory=list)

    @property
    def label(self) -> str:
        return ".".join(str(n) for n in self.version)


@dataclass
class UpdateCheck:
    """Outcome of one check. ``status`` is ``"update"``, ``"current"`` or ``"error"``."""
    status: str
    current: str = __version__
    release: Optional[ReleaseInfo] = None
    installer: Optional[Asset] = None
    message: str = ""

    @property
    def available(self) -> bool:
        return self.status == "update"


# --------------------------------------------------------------------------- #
# versions
# --------------------------------------------------------------------------- #
def parse_version(text: str) -> Optional[tuple[int, ...]]:
    """``"v0.3.1"`` -> ``(0, 3, 1)``. None when there is no leading number.

    Anything after the numeric part (``-rc1``, ``+build``) is ignored, so a
    pre-release tag compares as its base version. Pre-releases are also left
    out by the API endpoint used, which returns the latest full release.
    """
    m = re.match(r"\s*[vV]?(\d+(?:\.\d+)*)", str(text or ""))
    if not m:
        return None
    return tuple(int(part) for part in m.group(1).split("."))


def is_newer(candidate: tuple[int, ...], current: tuple[int, ...]) -> bool:
    """Whether ``candidate`` is a later version (``0.3`` equals ``0.3.0``)."""
    n = max(len(candidate), len(current))
    pad = lambda v: tuple(v) + (0,) * (n - len(v))          # noqa: E731
    return pad(candidate) > pad(current)


# --------------------------------------------------------------------------- #
# the release record
# --------------------------------------------------------------------------- #
def _trusted(url: str, fallback: str = "") -> str:
    """A link from the reply, kept only if it points into this project on GitHub."""
    url = str(url or "")
    return url if url.startswith(_TRUSTED_PREFIX) else fallback


def parse_release(data: dict) -> ReleaseInfo:
    """Turn the API's JSON for one release into a :class:`ReleaseInfo`."""
    if not isinstance(data, dict):
        raise UpdateError("GitHub sent a reply that is not a release record.")
    tag = str(data.get("tag_name") or "")
    version = parse_version(tag)
    if version is None:
        raise UpdateError(f"The latest release has a tag that is not a version: {tag!r}.")
    assets = []
    for a in data.get("assets") or []:
        if not isinstance(a, dict):
            continue
        url = _trusted(a.get("browser_download_url"))
        if not url or not a.get("name"):
            continue
        digest = str(a.get("digest") or "")
        assets.append(Asset(
            name=str(a["name"]), url=url, size=int(a.get("size") or 0),
            sha256=digest[7:] if digest.startswith("sha256:") else ""))
    return ReleaseInfo(
        version=version, tag=tag,
        url=_trusted(data.get("html_url"), RELEASES_PAGE),
        notes=str(data.get("body") or "").strip(),
        published=str(data.get("published_at") or ""),
        assets=assets)


def installer_for(assets: list[Asset], system: Optional[str] = None,
                  machine: Optional[str] = None) -> Optional[Asset]:
    """The release file for this computer, or None if the release has none.

    The build workflow names them ``Phloemetry-arm64.dmg`` and
    ``Phloemetry-x86_64.dmg`` (macOS) and ``Phloemetry-windows-x64.zip``.
    A Mac never gets the other architecture's disk image: an Intel Mac cannot
    run the Apple Silicon build, and the reverse would run under translation.
    """
    system = (system or platform.system()).lower()
    machine = (machine or platform.machine()).lower()
    if system == "darwin":
        arch = "arm64" if machine in ("arm64", "aarch64") else "x86_64"
        wanted = [a for a in assets if a.name.lower().endswith(".dmg") and arch in a.name.lower()]
    elif system == "windows":
        wanted = [a for a in assets
                  if "windows" in a.name.lower() and a.name.lower().endswith((".zip", ".exe", ".msi"))]
    else:
        wanted = []
    return wanted[0] if wanted else None


# --------------------------------------------------------------------------- #
# network
# --------------------------------------------------------------------------- #
def _ssl_context() -> ssl.SSLContext:
    """Certificate checking that also works inside the packaged app.

    A frozen Python on macOS has no system certificate file to find, so the
    ``certifi`` bundle is used when it is installed. Verification is never
    switched off.
    """
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:                               # noqa: BLE001
        return ssl.create_default_context()


def fetch_latest(timeout: float = TIMEOUT_S) -> ReleaseInfo:
    """Ask GitHub for the latest published release. Raises :class:`UpdateError`."""
    req = urllib.request.Request(LATEST_URL, headers={
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": f"Phloemetry/{__version__}",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            raw = resp.read(MAX_REPLY_BYTES + 1)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise UpdateError("GitHub lists no public release of Phloemetry yet.") from e
        if e.code in (403, 429):
            raise UpdateError("GitHub is limiting requests from this network. "
                              "Try again in an hour.") from e
        raise UpdateError(f"GitHub answered with an error ({e.code}).") from e
    except (urllib.error.URLError, TimeoutError, OSError, ssl.SSLError) as e:
        raise UpdateError("Could not reach GitHub. Check the internet connection.") from e
    if len(raw) > MAX_REPLY_BYTES:
        raise UpdateError("GitHub sent an unexpectedly large reply.")
    try:
        return parse_release(json.loads(raw.decode("utf-8")))
    except (ValueError, UnicodeDecodeError) as e:
        raise UpdateError("GitHub sent a reply that could not be read.") from e


def check(current: str = __version__,
          fetch: Callable[[], ReleaseInfo] = fetch_latest) -> UpdateCheck:
    """Compare the running version with the latest release. Never raises."""
    try:
        release = fetch()
    except UpdateError as e:
        return UpdateCheck(status="error", current=current, message=str(e))
    except Exception as e:                          # noqa: BLE001
        return UpdateCheck(status="error", current=current,
                           message=f"The update check failed ({type(e).__name__}).")
    mine = parse_version(current) or (0,)
    if is_newer(release.version, mine):
        return UpdateCheck(status="update", current=current, release=release,
                           installer=installer_for(release.assets),
                           message=f"Phloemetry {release.label} is available "
                                   f"(this is {current}).")
    return UpdateCheck(status="current", current=current, release=release,
                       message=f"Phloemetry {current} is up to date.")


# --------------------------------------------------------------------------- #
# when to check on its own
# --------------------------------------------------------------------------- #
def auto_check_enabled() -> bool:
    return bool(appconfig.get_pref(PREF_ENABLED, True))


def set_auto_check_enabled(on: bool) -> None:
    appconfig.set_pref(PREF_ENABLED, bool(on))


def auto_check_due(now: Optional[_dt.datetime] = None) -> bool:
    """Whether the once-a-day automatic check should run now."""
    if not auto_check_enabled():
        return False
    last = appconfig.get_pref(PREF_LAST_CHECKED)
    if not last:
        return True
    try:
        then = _dt.datetime.fromisoformat(str(last))
    except ValueError:
        return True
    now = now or _dt.datetime.now(_dt.timezone.utc)
    if then.tzinfo is None:
        then = then.replace(tzinfo=_dt.timezone.utc)
    return now - then >= CHECK_INTERVAL or then > now


def record_checked(now: Optional[_dt.datetime] = None) -> None:
    now = now or _dt.datetime.now(_dt.timezone.utc)
    appconfig.set_pref(PREF_LAST_CHECKED, now.isoformat())


def skip_version(release: ReleaseInfo) -> None:
    """Stop the automatic check from announcing this release again."""
    appconfig.set_pref(PREF_SKIPPED, release.label)


def is_skipped(release: ReleaseInfo) -> bool:
    return appconfig.get_pref(PREF_SKIPPED) == release.label
