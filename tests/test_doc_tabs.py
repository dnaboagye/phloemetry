"""Document tabs: each open tab keeps its own work when another comes forward."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox, QTabBar

from tests.test_pore_edits import C, _circle, _gray

RIGHT = QTabBar.ButtonPosition.RightSide


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def images(tmp_path):
    paths = []
    for name in ("first.png", "second.png", "third.png"):
        p = tmp_path / "pics" / name
        p.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(p), _gray())
        paths.append(str(p))
    return paths


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    from phloemetry.core import appconfig
    monkeypatch.setattr(appconfig, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(appconfig, "PREFS_FILE", tmp_path / "prefs.json")
    monkeypatch.setattr(appconfig, "PROJECTS_FILE", tmp_path / "projects.json")
    from phloemetry.ui.main_window import MainWindow
    w = MainWindow()
    w.prompt_occlusions = False

    def no_dialog(*_a, **_k):
        raise AssertionError("a dialog was opened")
    monkeypatch.setattr(QMessageBox, "exec", no_dialog)
    return w


def _open(w, monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (path, ""))
    w.open_image()
    assert w.loaded is not None and w.loaded.path == path


def _analyze(w):
    """A result with nine pores, made the way the reviewer makes one by hand."""
    w._apply_manual_calibration(0.1)
    assert w._ensure_result()
    w._set_tube(_circle(*C, 100), redetect=True)
    assert len(w.result.pores) == 9


def _tab(w, path):
    return w._doc_index(path)


def test_results_and_unsaved_edits_survive_a_tab_switch(window, images, monkeypatch):
    w = window
    _open(w, monkeypatch, images[0])
    _analyze(w)
    w._toggle_pore(w.result.pores[0].id)             # an edit that is saved nowhere
    result, undo = w.result, len(w._undo_stack)
    assert w._dirty and result.image_stats.count == 8

    _open(w, monkeypatch, images[1])                 # a second tab; no question asked
    assert w.doc_tabs.count() == 2 and w.result is None and not w._dirty
    assert not w._undo_stack and w.canvas.result is None

    w.doc_tabs.setCurrentIndex(_tab(w, images[0]))
    assert w.loaded.path == images[0]
    assert w.result is result and w.canvas.result is result
    assert w.result.image_stats.count == 8 and w._dirty
    assert len(w._undo_stack) == undo
    assert w.calibration is not None and abs(w.calibration.um_per_px - 0.1) < 1e-9
    assert w.ribbon.isVisibleTo(w)                   # the correction tools are back
    w.undo()
    assert w.result.image_stats.count == 9           # the history came along

    w.doc_tabs.setCurrentIndex(_tab(w, images[1]))
    assert w.loaded.path == images[1] and w.result is None
    assert not w.act_undo.isEnabled()


def test_each_tab_keeps_its_own_settings(window, images, monkeypatch):
    w = window
    _open(w, monkeypatch, images[0])
    panel = w.params_panel
    panel.min_area.setValue(0.37)
    panel.k_enabled.setChecked(True)
    panel.k_length.setValue(321.0)
    panel.k_tilt.setChecked(True)
    _open(w, monkeypatch, images[1])
    panel.min_area.setValue(0.05)
    panel.k_enabled.setChecked(False)
    panel.k_tilt.setChecked(False)
    panel.exclude_edge.setChecked(not panel.exclude_edge.isChecked())
    second_edge = panel.exclude_edge.isChecked()

    w.doc_tabs.setCurrentIndex(_tab(w, images[0]))
    assert abs(panel.min_area.value() - 0.37) < 1e-9
    assert panel.k_enabled.isChecked() and abs(panel.k_length.value() - 321.0) < 1e-9
    assert panel.k_length.isEnabled() and panel.k_tilt.isChecked()
    assert panel.k_flat_ratio.isEnabled()
    assert panel.exclude_edge.isChecked() is not second_edge
    assert abs(panel.params().pores.min_area_um2 - 0.37) < 1e-9

    w.doc_tabs.setCurrentIndex(_tab(w, images[1]))
    assert abs(panel.min_area.value() - 0.05) < 1e-9
    assert not panel.k_enabled.isChecked() and not panel.k_length.isEnabled()
    assert not panel.k_flat_ratio.isEnabled()
    assert panel.exclude_edge.isChecked() is second_edge


def test_measurements_drawn_on_the_image_and_the_view_survive(window, images, monkeypatch):
    w = window
    _open(w, monkeypatch, images[0])
    w._apply_manual_calibration(0.1)
    w.canvas._finish_measure_line(QPointF(40, 40), QPointF(140, 40))
    drawn = list(w.canvas._annot_items)
    assert len(drawn) == 2                           # the line and its length
    w.canvas.scale(3.0, 3.0)
    zoom = w.canvas.transform().m11()

    _open(w, monkeypatch, images[1])
    assert not w.canvas._annot_items
    assert abs(w.canvas.transform().m11() - zoom) > 1e-6

    w.doc_tabs.setCurrentIndex(_tab(w, images[0]))
    assert w.canvas._annot_items == drawn
    assert all(it.scene() is w.canvas.scene() for it in drawn)
    assert abs(w.canvas.transform().m11() - zoom) < 1e-9


def test_opening_an_image_that_is_open_brings_its_tab_forward(window, images, monkeypatch):
    w = window
    _open(w, monkeypatch, images[0])
    _analyze(w)
    result = w.result
    _open(w, monkeypatch, images[1])
    _open(w, monkeypatch, images[0])                 # not loaded a second time
    assert w.doc_tabs.count() == 2 and w.result is result
    assert w.doc_tabs.currentIndex() == _tab(w, images[0])


def test_every_tab_has_a_close_button_that_closes_that_tab(window, images, monkeypatch):
    from phloemetry.ui.main_window import _TabCloseButton
    w = window
    for p in images:
        _open(w, monkeypatch, p)
    buttons = [w.doc_tabs.tabButton(i, RIGHT) for i in range(3)]
    assert all(isinstance(b, _TabCloseButton) for b in buttons)
    assert all(b.width() >= 18 and b.height() >= 18 for b in buttons)
    assert not w.doc_tabs.tabsClosable()             # no second, stylesheet button
    w.doc_tabs.moveTab(0, 2)                         # dragged to the end
    first = w.doc_tabs.tabButton(_tab(w, images[0]), RIGHT)
    first.click()                                    # a tab that is not on screen
    assert w.doc_tabs.count() == 2 and _tab(w, images[0]) < 0
    assert w.loaded.path == images[2]                # the one on screen stays
    assert images[0] not in w._doc_states


def test_closing_the_tab_on_screen_shows_its_neighbour_as_it_was(window, images, monkeypatch):
    w = window
    _open(w, monkeypatch, images[0])
    _analyze(w)
    w._dirty = False                                 # as after an export
    result = w.result
    _open(w, monkeypatch, images[1])
    w.doc_tabs.tabButton(_tab(w, images[1]), RIGHT).click()
    assert w.doc_tabs.count() == 1 and w.loaded.path == images[0]
    assert w.result is result and w.canvas.result is result
    w.doc_tabs.tabButton(0, RIGHT).click()           # the last one: back to the start page
    assert w.doc_tabs.count() == 0 and w.loaded is None and w.result is None
    assert w.stack.currentIndex() == w.PAGE_WELCOME and not w._doc_states


def test_closing_a_tab_with_unsaved_work_asks_first(window, images, monkeypatch):
    w = window
    _open(w, monkeypatch, images[0])
    _analyze(w)                                      # unsaved
    _open(w, monkeypatch, images[1])
    asked = []
    monkeypatch.setattr(w, "_confirm_leave_current", lambda verb: asked.append(verb) or False)
    w.doc_tabs.tabButton(_tab(w, images[0]), RIGHT).click()
    assert asked == ["close it"]
    assert w.doc_tabs.count() == 2                   # cancelled: nothing closed
    assert w.loaded.path == images[0] and len(w.result.pores) == 9   # and it is shown
    monkeypatch.setattr(w, "_confirm_leave_current", lambda verb: True)
    w.doc_tabs.tabButton(_tab(w, images[0]), RIGHT).click()
    assert w.doc_tabs.count() == 1 and w.loaded.path == images[1]


def test_an_image_that_fails_to_load_leaves_the_open_tab_alone(window, images, monkeypatch, tmp_path):
    w = window
    _open(w, monkeypatch, images[0])
    _analyze(w)
    result = w.result
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: None)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(bad), ""))
    w.open_image()
    assert w.doc_tabs.count() == 1 and w.loaded.path == images[0]
    assert w.result is result and w.canvas.result is result and w._dirty


def test_tabs_do_not_change_while_an_analysis_runs(window, images, monkeypatch):
    w = window
    _open(w, monkeypatch, images[0])
    _open(w, monkeypatch, images[1])
    monkeypatch.setattr(w, "_job_running", lambda: True)
    w.doc_tabs.setCurrentIndex(_tab(w, images[0]))
    assert w.loaded.path == images[1]
    assert w.doc_tabs.currentIndex() == _tab(w, images[1])
    w.doc_tabs.tabButton(_tab(w, images[0]), RIGHT).click()
    assert w.doc_tabs.count() == 2


def test_model_menu_holds_builder_v1_then_arya_1(window):
    """Three built-in models, and the Analyze tab starts on Builder V1."""
    panel = window.params_panel
    combo = panel.model_combo
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "Builder V1  (built-in)", "Arya 1  (built-in)", "Builder V2  (built-in)",
        "Browse for .onnx file…"]
    assert combo.currentIndex() == 0 and panel._model_path.endswith("Builder V1/model.onnx")
    panel.strategy.setCurrentIndex(1)                    # model mode
    assert window._strategy_label(panel.params()) == "Model Builder V1 is analyzing"
    combo.setCurrentIndex(1)
    assert panel.params().model_name.endswith("Arya 1/model.onnx")
    assert window._strategy_label(panel.params()) == "Model Arya 1 is analyzing"
