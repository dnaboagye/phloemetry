"""The update check: versions, the release record, when it runs, and what the
main window does with the answer. No test here touches the network."""

import datetime as dt
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from phloemetry.core import appconfig, updates

BASE = f"https://github.com/{updates.REPO}"


def _api_release(tag="v1.4.0", assets=("Phloemetry-arm64.dmg", "Phloemetry-x86_64.dmg",
                                       "Phloemetry-windows-x64.zip")):
    """What api.github.com returns for a release, cut down to the fields read."""
    return {
        "tag_name": tag, "name": tag, "draft": False, "prerelease": False,
        "published_at": "2027-01-15T07:54:25Z",
        "html_url": f"{BASE}/releases/tag/{tag}",
        "body": "Several sieve tubes per image.\n<b>not markup</b>",
        "assets": [{"name": n, "size": 197_756_157, "digest": "sha256:" + "ab" * 32,
                    "browser_download_url": f"{BASE}/releases/download/{tag}/{n}"}
                   for n in assets],
    }


@pytest.fixture
def prefs_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(appconfig, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(appconfig, "PREFS_FILE", tmp_path / "prefs.json")
    monkeypatch.setattr(appconfig, "PROJECTS_FILE", tmp_path / "projects.json")
    return tmp_path


# --------------------------------------------------------------------------- #
# versions
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text,expected", [
    ("v1.3.1", (1, 3, 1)), ("1.3.1", (1, 3, 1)), ("V1.0", (1, 0)), (" v2.10.3-rc1", (2, 10, 3)),
    ("release-7", None), ("", None), (None, None),
])
def test_parse_version(text, expected):
    assert updates.parse_version(text) == expected


def test_versions_compare_as_numbers_not_text():
    assert updates.is_newer((0, 10, 0), (0, 9, 9))          # "0.10" > "0.9"
    assert updates.is_newer((1, 3, 1), (1, 3))
    assert not updates.is_newer((1, 3), (1, 3, 0))           # equal
    assert not updates.is_newer((1, 3, 0), (1, 3, 1))        # a newer local build is not offered a downgrade


# --------------------------------------------------------------------------- #
# the release record
# --------------------------------------------------------------------------- #
def test_parse_release_reads_tag_notes_and_assets():
    rel = updates.parse_release(_api_release())
    assert rel.version == (1, 4, 0) and rel.label == "1.4.0" and rel.tag == "v1.4.0"
    assert rel.url == f"{BASE}/releases/tag/v1.4.0"
    assert [a.name for a in rel.assets] == ["Phloemetry-arm64.dmg", "Phloemetry-x86_64.dmg",
                                            "Phloemetry-windows-x64.zip"]
    assert rel.assets[0].sha256 == "ab" * 32 and rel.assets[0].size == 197_756_157


def test_links_that_leave_the_project_are_dropped():
    """A reply is only data. Addresses outside this project's GitHub pages are never opened."""
    data = _api_release()
    data["html_url"] = "https://example.com/phish"
    data["assets"][0]["browser_download_url"] = "https://evil.example/Phloemetry-arm64.dmg"
    data["assets"][1]["browser_download_url"] = "http://github.com/dnaboagye/phloemetry/x.dmg"
    rel = updates.parse_release(data)
    assert rel.url == updates.RELEASES_PAGE
    assert [a.name for a in rel.assets] == ["Phloemetry-windows-x64.zip"]


@pytest.mark.parametrize("bad", [None, [], "x", {"tag_name": "nightly"}, {}])
def test_a_reply_that_is_not_a_versioned_release_is_an_error(bad):
    with pytest.raises(updates.UpdateError):
        updates.parse_release(bad)


def test_installer_for_this_computer():
    assets = updates.parse_release(_api_release()).assets
    pick = lambda s, m: getattr(updates.installer_for(assets, s, m), "name", None)   # noqa: E731
    assert pick("Darwin", "arm64") == "Phloemetry-arm64.dmg"
    assert pick("Darwin", "x86_64") == "Phloemetry-x86_64.dmg"
    assert pick("Windows", "AMD64") == "Phloemetry-windows-x64.zip"
    assert pick("Linux", "x86_64") is None
    # A release may lack an Intel disk image: an Intel Mac is not
    # handed the Apple Silicon one.
    only_arm = updates.parse_release(_api_release(assets=("Phloemetry-arm64.dmg",))).assets
    assert updates.installer_for(only_arm, "Darwin", "x86_64") is None


# --------------------------------------------------------------------------- #
# check()
# --------------------------------------------------------------------------- #
def test_check_reports_update_current_and_error_without_raising():
    fetch = lambda: updates.parse_release(_api_release("v1.4.0"))                    # noqa: E731
    new = updates.check(current="1.3.1", fetch=fetch)
    assert new.available and new.release.label == "1.4.0" and "1.4.0" in new.message

    same = updates.check(current="1.4.0", fetch=fetch)
    assert same.status == "current" and not same.available
    ahead = updates.check(current="1.5.0", fetch=fetch)
    assert ahead.status == "current"

    def offline():
        raise updates.UpdateError("Could not reach GitHub. Check the internet connection.")
    err = updates.check(current="1.3.1", fetch=offline)
    assert err.status == "error" and "GitHub" in err.message and err.release is None

    def broken():
        raise ValueError("boom")
    assert updates.check(current="1.3.1", fetch=broken).status == "error"


def test_fetch_latest_turns_http_and_network_failures_into_update_errors(monkeypatch):
    import io
    import json
    import urllib.error

    class Reply(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    seen = {}

    def ok(req, timeout=None, context=None):
        seen["url"], seen["agent"], seen["ctx"] = req.full_url, req.get_header("User-agent"), context
        return Reply(json.dumps(_api_release()).encode())
    monkeypatch.setattr(updates.urllib.request, "urlopen", ok)
    assert updates.fetch_latest().label == "1.4.0"
    assert seen["url"] == updates.LATEST_URL and seen["url"].startswith("https://api.github.com/")
    assert seen["agent"].startswith("Phloemetry/")
    import ssl
    assert seen["ctx"].verify_mode == ssl.CERT_REQUIRED and seen["ctx"].check_hostname

    def raiser(exc):
        def f(req, timeout=None, context=None):
            raise exc
        return f
    for exc, word in [(urllib.error.HTTPError(updates.LATEST_URL, 404, "nf", {}, None), "no public release"),
                      (urllib.error.HTTPError(updates.LATEST_URL, 403, "rl", {}, None), "limiting"),
                      (urllib.error.HTTPError(updates.LATEST_URL, 500, "e", {}, None), "500"),
                      (urllib.error.URLError("no route"), "Could not reach"),
                      (TimeoutError(), "Could not reach")]:
        monkeypatch.setattr(updates.urllib.request, "urlopen", raiser(exc))
        with pytest.raises(updates.UpdateError, match=word):
            updates.fetch_latest()

    monkeypatch.setattr(updates.urllib.request, "urlopen",
                        lambda req, timeout=None, context=None: Reply(b"<html>not json"))
    with pytest.raises(updates.UpdateError, match="could not be read"):
        updates.fetch_latest()
    monkeypatch.setattr(updates.urllib.request, "urlopen",
                        lambda req, timeout=None, context=None: Reply(b" " * (updates.MAX_REPLY_BYTES + 5)))
    with pytest.raises(updates.UpdateError, match="large"):
        updates.fetch_latest()


# --------------------------------------------------------------------------- #
# when the automatic check runs
# --------------------------------------------------------------------------- #
def test_automatic_check_runs_once_a_day_and_can_be_switched_off(prefs_in_tmp):
    now = dt.datetime(2027, 1, 20, 9, 0, tzinfo=dt.timezone.utc)
    assert updates.auto_check_enabled() and updates.auto_check_due(now)      # first run
    updates.record_checked(now)
    assert not updates.auto_check_due(now + dt.timedelta(hours=23))
    assert updates.auto_check_due(now + dt.timedelta(hours=24))
    assert updates.auto_check_due(now - dt.timedelta(days=2))                # clock set back
    updates.set_auto_check_enabled(False)
    assert not updates.auto_check_due(now + dt.timedelta(days=30))
    updates.set_auto_check_enabled(True)
    appconfig.set_pref(updates.PREF_LAST_CHECKED, "not a date")
    assert updates.auto_check_due(now)


def test_a_skipped_version_is_remembered_until_a_newer_one(prefs_in_tmp):
    r4 = updates.parse_release(_api_release("v1.4.0"))
    r5 = updates.parse_release(_api_release("v1.5.0"))
    assert not updates.is_skipped(r4)
    updates.skip_version(r4)
    assert updates.is_skipped(r4) and not updates.is_skipped(r5)


# --------------------------------------------------------------------------- #
# the main window
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp, prefs_in_tmp, monkeypatch):
    from phloemetry.ui.main_window import MainWindow
    w = MainWindow()
    w.seen = {"told": [], "opened": [], "asked": 0}
    monkeypatch.setattr(w, "_tell", lambda title, text, warning=False: w.seen["told"].append((title, warning)))
    monkeypatch.setattr(w, "_open_url", lambda url: w.seen["opened"].append(url))
    w.answer = "later"

    def ask(result):
        w.seen["asked"] += 1
        return w.answer
    monkeypatch.setattr(w, "_ask_update", ask)
    return w


def _result(tag="v1.4.0", current="1.3.1", **kw):
    return updates.check(current=current, fetch=lambda: updates.parse_release(_api_release(tag, **kw)))


def test_a_window_does_not_go_to_the_network_by_itself(window, monkeypatch):
    """Only the app entry point schedules the check, and only when it is due."""
    called = []
    monkeypatch.setattr(window, "check_for_updates", lambda manual=True: called.append(manual))
    updates.set_auto_check_enabled(False)
    window.schedule_update_check(delay_ms=0)
    from PySide6.QtWidgets import QApplication
    QApplication.processEvents()
    assert called == []
    updates.set_auto_check_enabled(True)
    window.schedule_update_check(delay_ms=0)
    import time
    deadline = time.time() + 2
    while not called and time.time() < deadline:
        QApplication.processEvents()
    assert called == [False]


def test_check_runs_off_the_gui_thread_and_delivers_its_result(window):
    from PySide6.QtWidgets import QApplication
    import threading
    import time
    from phloemetry.version import __version__
    where = {}

    def fetch():
        where["thread"] = threading.current_thread().name
        return updates.parse_release(_api_release(f"v{__version__}"))
    window._update_fetch = fetch
    window.check_for_updates(manual=True)
    window.check_for_updates(manual=True)            # a second click while one is running: ignored
    deadline = time.time() + 5
    while window._update_check_running and time.time() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    assert where["thread"] == "phloemetry-update-check"
    assert not window._update_check_running
    assert window.seen["told"] == [("No update available", False)]
    assert appconfig.get_pref(updates.PREF_LAST_CHECKED)


def test_download_opens_the_installer_for_this_computer_in_the_browser(window, monkeypatch):
    monkeypatch.setattr(updates.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(updates.platform, "machine", lambda: "arm64")
    window.answer = "download"
    window._on_update_checked(_result(), manual=False)
    assert window.seen["asked"] == 1
    assert window.seen["opened"] == [f"{BASE}/releases/download/v1.4.0/Phloemetry-arm64.dmg"]
    assert "Phloemetry-arm64.dmg" in window.statusBar().currentMessage()

    # No installer for this machine: the release page instead.
    monkeypatch.setattr(updates.platform, "machine", lambda: "x86_64")
    window._on_update_checked(_result(assets=("Phloemetry-arm64.dmg",)), manual=True)
    assert window.seen["opened"][-1] == f"{BASE}/releases/tag/v1.4.0"


def test_skip_silences_the_automatic_check_but_not_a_manual_one(window):
    window.answer = "skip"
    window._on_update_checked(_result(), manual=False)
    assert window.seen["asked"] == 1 and window.seen["opened"] == []
    window._on_update_checked(_result(), manual=False)           # skipped: stays silent
    assert window.seen["asked"] == 1
    window._on_update_checked(_result("v1.5.0"), manual=False)   # a newer one is announced
    assert window.seen["asked"] == 2
    window._on_update_checked(_result(), manual=True)            # asked for: always shown
    assert window.seen["asked"] == 3


def test_an_automatic_check_says_nothing_when_there_is_nothing_or_no_network(window):
    window._on_update_checked(_result("v1.3.1"), manual=False)
    offline = updates.UpdateCheck(status="error", message="Could not reach GitHub.")
    window._on_update_checked(offline, manual=False)
    assert window.seen == {"told": [], "opened": [], "asked": 0}
    assert appconfig.get_pref(updates.PREF_LAST_CHECKED)         # the successful one counted
    window._on_update_checked(offline, manual=True)
    assert window.seen["told"] == [("Could not check for updates", True)]


def test_only_github_addresses_are_handed_to_the_browser(qapp, prefs_in_tmp, monkeypatch):
    from phloemetry.ui import main_window as mw
    opened = []
    monkeypatch.setattr(mw.QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    w = mw.MainWindow()
    w._open_url("https://example.com/x.dmg")
    w._open_url("file:///etc/passwd")
    w._open_url(f"{BASE}/releases")
    assert opened == [f"{BASE}/releases"]


def test_help_menu_has_the_check_and_the_switch(window):
    assert window.act_check_updates.text().startswith("Check for updates")
    assert window.act_auto_updates.isChecked()
    window.act_auto_updates.setChecked(False)
    assert not updates.auto_check_enabled()
