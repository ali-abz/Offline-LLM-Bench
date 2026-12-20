"""Qt desktop workspace for the offline benchmark CLI."""
from collections import deque
from datetime import datetime
from importlib.resources import files
import json
import os
import re
from pathlib import Path
import sys
import time
import uuid

from PyQt6.QtCore import (QEvent, QItemSelectionModel, QObject, QPointF, QProcess, QProcessEnvironment, QSettings,
                          QRectF, Qt, QTimer, QUrl, pyqtSignal)
from PyQt6.QtGui import QColor, QDesktopServices, QFont, QPainter, QPalette, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QStackedWidget, QStyledItemDelegate,
    QStyle, QStyleOptionSpinBox, QStyleOptionViewItem, QTableWidget, QTableWidgetItem, QToolTip, QVBoxLayout, QWidget,
)

from . import hardware, planning
from .image_decision import IMAGE_SCOPES

MODEL_CATEGORIES = {
    "generation": "Instruct", "embedding": "Embedding", "decision": "Decision", "all": "All models",
}

GENERATION_QUALITY = (("Full", "full"), ("Quick (16)", "quick"), ("Quick → Full", "shortlist"), ("Off", "off"))
QUALITY_OPTIONS = {
    "generation": GENERATION_QUALITY,
    "embedding": (("Retrieval", "full"), ("Off", "off")),
    "decision": (("Text (32)", "full"), ("Text · Quick (16)", "quick"), ("Image (16)", "image"),
                 ("Both (48)", "both"), ("Off", "off")),
    "all": GENERATION_QUALITY,
}
WORKLOAD_NAMES = {
    "generation-short": "Generate from a short prompt",
    "generation-long": "Generate from a long prompt",
    "embedding-single": "Embed one text",
    "embedding-batch": "Embed a batch of texts",
    "decision-short": "Decide from a short prompt",
    "decision-long": "Decide from a long prompt",
    "generation-fa-short": "Generate from a short Persian prompt",
    "generation-fa-long": "Generate from a long Persian prompt",
    "embedding-fa-single": "Embed one Persian text",
    "embedding-fa-batch": "Embed a Persian batch",
    "decision-fa-short": "Decide from a short Persian prompt",
    "decision-fa-long": "Decide from a long Persian prompt",
}
CASE_NAMES = {
    "instructions": "Follow instructions", "extraction": "Extract JSON fields",
    "grounded": "Answer from a passage", "reasoning": "Short reasoning",
    "programming-writing": "Write code", "programming-tracing": "Trace code",
    "programming-repair": "Repair code", "language": "Language understanding",
    "colloquial": "Conversational Persian", "correction": "Writing correction",
    "routing": "Request routing", "evidence": "Evidence judgments",
    "policy": "Apply a policy", "validation": "Validate a record",
}
REPEAT_NAMES = {"first_on_worker": "first request on this worker", "resident": "model stays loaded",
                "independent": "fresh worker"}

THEME_COLORS = {
    "grid": ("#dce8e4", "#304057"), "muted": ("#587074", "#a9b8cb"),
    "cpu": ("#087d6e", "#57d4bc"), "ram": ("#7557b6", "#bda5ff"),
    "gpu": ("#b36b20", "#ffba73"), "blocked": ("#f2f5fa", "#202837"),
    "blocked_selection": ("#e4eaf3", "#343f51"), "blocked_text": ("#65758a", "#a3b0c1"),
    "selection": ("#e1edff", "#29456c"), "accent": ("#245eca", "#8db9ff"),
    "check_text": ("#ffffff", "#101e33"), "arrow": ("#587191", "#b3c5df"),
    "disabled_arrow": ("#9aabc0", "#78879e"), "success": ("#087666", "#73d9b2"),
    "failure": ("#a04c3d", "#ffa79a"),
}


def theme_color(name):
    return QColor(THEME_COLORS[name][QApplication.instance().property("theme") != "light"])


def label(text="", name=None):
    item = QLabel(text)
    item.setTextFormat(Qt.TextFormat.PlainText)
    if name:
        item.setObjectName(name)
    return item


def button(text, callback, name=None):
    item = QPushButton(text)
    if name:
        item.setObjectName(name)
    item.clicked.connect(callback)
    return item


def card(title, subtitle=""):
    panel = QFrame(objectName="card")
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(17, 15, 17, 15)
    layout.setSpacing(9)
    layout.addWidget(label(title, "sectionTitle"))
    if subtitle:
        detail = label(subtitle, "muted")
        detail.setWordWrap(True)
        layout.addWidget(detail)
    return panel, layout


def gib(value):
    return "—" if value is None else f"{value / hardware.GIB:,.2f} GiB"


class Command(QObject):
    """Asynchronous CLI invocation with separate output and event streams."""

    received = pyqtSignal(dict)
    done = pyqtSignal(int, bytes, str)

    def __init__(self, owner, arguments, events=False):
        super().__init__(owner)
        self.events = events
        self.output = bytearray()
        self.errors = bytearray()
        self.process = QProcess(self)
        self.process.setProgram(sys.executable)
        self.process.setArguments(["-m", "llmbench", *arguments])
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        self.process.setProcessEnvironment(env)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.readyReadStandardError.connect(self.read_errors)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)

    def start(self):
        self.process.start()

    def read_output(self):
        self.output.extend(bytes(self.process.readAllStandardOutput()))
        if self.events:
            payload = bytes(self.output).split(b"\n")
            self.output = bytearray(payload.pop())
            for line in payload:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                    if isinstance(event, dict):
                        self.received.emit(event)
                except (UnicodeError, ValueError):
                    self.errors.extend(line + b"\n")

    def read_errors(self):
        self.errors.extend(bytes(self.process.readAllStandardError()))

    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.done.emit(2, b"", self.process.errorString())
            self.deleteLater()

    def finished(self, status, exit_status):
        self.read_output()
        self.read_errors()
        if exit_status == QProcess.ExitStatus.CrashExit:
            status = 2
            self.errors.extend(b"\nThe benchmark command exited unexpectedly.")
        self.done.emit(status, bytes(self.output), self.errors.decode("utf-8", "replace").strip())
        self.deleteLater()


class Timeline(QWidget):
    """Recent system CPU utilization and available RAM from CLI events."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(155)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.samples = deque(maxlen=144)
        self.total_ram = None

    def reset(self):
        self.samples.clear()
        self.update()

    def add_sample(self, value):
        self.samples.append(value)
        self.update()

    def paintEvent(self, _):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width, height = self.width(), self.height()
        painter.setFont(QFont("Sans Serif", 9))
        x0, x1, y0, y1 = 39, width - 18, 12, height - 23
        for value in (0, 25, 50, 75, 100):
            y = y1 - value * (y1 - y0) / 100
            painter.setPen(theme_color("grid"))
            painter.drawLine(QPointF(x0, y), QPointF(x1, y))
            painter.setPen(theme_color("muted"))
            painter.drawText(QPointF(3, y + 4), str(value))
        if not self.samples:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Waiting for runtime samples")
            return
        start = self.samples[0]["seconds"]
        duration = max(1, self.samples[-1]["seconds"] - start)
        for key, color, divisor in (("system_cpu_percent", "cpu", 100),
                                    ("ram_available_bytes", "ram", self.total_ram),
                                    ("gpu_percent", "gpu", 100)):
            if not divisor:
                continue
            points = QPolygonF()
            for sample in self.samples:
                value = sample.get(key)
                if value is None:
                    continue
                x = x0 + (x1 - x0) * (sample["seconds"] - start) / duration
                y = y1 - (y1 - y0) * min(1, max(0, value / divisor))
                points.append(QPointF(x, y))
            painter.setPen(QPen(theme_color(color), 2))
            if len(points) > 1:
                painter.drawPolyline(points)
            elif points:
                painter.drawEllipse(points[0], 2, 2)
        painter.setPen(theme_color("muted"))
        painter.drawText(QPointF(x0, height - 4), f"{start:.0f} s")
        painter.drawText(QPointF(max(x0 + 34, x1 - 35), height - 4), f"{self.samples[-1]['seconds']:.0f} s")


class ModelRowStyle(QStyledItemDelegate):
    def paint(self, painter, option, index):
        blocked = index.data(Qt.ItemDataRole.UserRole + 1)
        selected = option.state & QStyle.StateFlag.State_Selected
        if index.column() != 0:
            if blocked:
                option = QStyleOptionViewItem(option)
                option.palette.setColor(QPalette.ColorRole.Highlight, theme_color("blocked_selection"))
                option.palette.setColor(QPalette.ColorRole.HighlightedText, theme_color("blocked_text"))
            super().paint(painter, option, index)
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if selected:
            painter.fillRect(option.rect, theme_color("blocked_selection" if blocked else "selection"))
        elif blocked:
            painter.fillRect(option.rect, theme_color("blocked"))
        elif index.row() % 2:
            painter.fillRect(option.rect, option.palette.alternateBase())
        checked = index.data(Qt.ItemDataRole.CheckStateRole) == Qt.CheckState.Checked.value
        x, y = option.rect.left() + 8, option.rect.center().y() - 9
        if blocked:
            painter.setPen(theme_color("blocked_text"))
            painter.drawText(option.rect, Qt.AlignmentFlag.AlignCenter, "—")
        else:
            painter.setPen(QPen(theme_color("accent" if checked else "arrow"), 1.4))
            painter.setBrush(theme_color("accent") if checked else option.palette.base().color())
            painter.drawRoundedRect(QRectF(x, y, 18, 18), 4, 4)
            if checked:
                painter.setPen(QPen(theme_color("check_text"), 2.2, Qt.PenStyle.SolidLine,
                                    Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                painter.drawPolyline(QPolygonF([QPointF(x+4, y+9), QPointF(x+7.5, y+13), QPointF(x+14, y+5)]))
            painter.setPen(theme_color("accent" if checked else "muted"))
            text_rect = option.rect.adjusted(32, 0, -2, 0)
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter, "On" if checked else "Off")
        painter.restore()

    def editorEvent(self, event, model, option, index):
        if index.column() != 0:
            return super().editorEvent(event, model, option, index)
        if not index.flags() & Qt.ItemFlag.ItemIsUserCheckable or not index.flags() & Qt.ItemFlag.ItemIsEnabled:
            return False
        clicked = (event.type() == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton
                   and option.rect.contains(event.position().toPoint()))
        keyed = event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Select)
        if clicked or keyed:
            current = index.data(Qt.ItemDataRole.CheckStateRole)
            state = Qt.CheckState.Unchecked if current == Qt.CheckState.Checked.value else Qt.CheckState.Checked
            return model.setData(index, state.value, Qt.ItemDataRole.CheckStateRole)
        return False


def paint_step_arrows(field):
    option = QStyleOptionSpinBox()
    field.initStyleOption(option)
    painter = QPainter(field)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    for control, direction in ((QStyle.SubControl.SC_SpinBoxUp, -1), (QStyle.SubControl.SC_SpinBoxDown, 1)):
        rect = field.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option, control, field)
        if rect.isEmpty():
            continue
        x, y = rect.center().x(), rect.center().y()
        painter.setPen(QPen(theme_color("arrow" if field.isEnabled() else "disabled_arrow"), 1.4,
                            Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPolyline(QPolygonF([QPointF(x-3, y-direction), QPointF(x, y+direction*2),
                                        QPointF(x+3, y-direction)]))


class IntegerField(QSpinBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        paint_step_arrows(self)


class DecimalField(QDoubleSpinBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        paint_step_arrows(self)


class Desktop(QMainWindow):
    def __init__(self, models=None, output=None):
        super().__init__()
        self.setWindowTitle("Offline LLM Benchmark")
        self.resize(1390, 880)
        self.setMinimumSize(980, 710)
        self.models = []
        self.by_id = {}
        self.selected = set()
        self.model_category = "generation"
        self.quality_choices = {}
        self.can_switch_to_text = False
        self.host = {}
        self.run_dir = None
        self.cancel_file = None
        self.scanning = self.running = self.reporting = False
        self.closing = False
        self.scan_job = self.hardware_job = None
        self.reports = []
        self.result_preferences_loaded = False
        self.preferences = QSettings("LLMBench", "Desktop")
        if models is None:
            remembered = self.preferences.value("model_folder", "", type=str)
            if remembered and Path(remembered).is_dir():
                models = remembered
        self.current_index = 0
        self.model_count = 0
        self.setting_hints = {}
        self.current_action = ""
        self.current_input = ""
        self.receiving_output = False
        self.run_started_at = self.action_started_at = None
        self.elapsed_timer = QTimer(self)
        self.elapsed_timer.setInterval(500)
        self.elapsed_timer.timeout.connect(self.update_elapsed)

        root = QWidget(objectName="desktop")
        shell = QVBoxLayout(root)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        header = QFrame(objectName="appHeader")
        navigation = QHBoxLayout(header)
        navigation.setContentsMargins(21, 10, 21, 10)
        navigation.setSpacing(8)
        navigation.addWidget(label("∿", "brandMark"))
        navigation.addWidget(label("Offline LLM Benchmark", "brandName"))
        navigation.addSpacing(28)
        self.pages = QStackedWidget(objectName="workspacePages")
        self.nav = []
        for index, name in enumerate(("Models", "Hardware", "Benchmark", "Results")):
            item = button(name, lambda checked=False, i=index: self.goto(i), "navButton")
            item.setCheckable(True)
            navigation.addWidget(item)
            self.nav.append(item)
        navigation.addStretch()
        self.runtime_badge = label("Checking runtime…", "runtimeBadge")
        navigation.addWidget(self.runtime_badge)
        dark = QApplication.instance().property("theme") != "light"
        self.theme_button = button("Light theme" if dark else "Dark theme", self.toggle_theme, "themeButton")
        navigation.addWidget(self.theme_button)
        self.footer = label("Offline workspace", "statusBar")
        self.footer.setWordWrap(True)
        shell.addWidget(header)
        shell.addWidget(self.pages, 1)
        shell.addWidget(self.footer)
        self.setCentralWidget(root)
        self.pages.addWidget(self.models_page(models, output))
        self.pages.addWidget(self.hardware_page())
        self.pages.addWidget(self.benchmark_page())
        self.pages.addWidget(self.results_page())
        self.goto(0)

        self.refresh_timer = QTimer(self)
        self.refresh_timer.setSingleShot(True)
        self.refresh_timer.setInterval(140)
        self.refresh_timer.timeout.connect(self.refresh_admission)
        self.eligibility_timer = QTimer(self)
        self.eligibility_timer.setInterval(3000)
        self.eligibility_timer.timeout.connect(self.refresh_visible_admission)
        self.eligibility_timer.start()
        self.fetch_hardware()
        QTimer.singleShot(0, self.restore_results)
        if models:
            QTimer.singleShot(0, self.start_scan)
        self.update_controls()

    def page(self, title, caption):
        view = QWidget()
        layout = QVBoxLayout(view)
        layout.setContentsMargins(24, 17, 24, 16)
        layout.setSpacing(12)
        layout.addWidget(label(title, "pageTitle"))
        if caption:
            intro = label(caption, "muted")
            intro.setWordWrap(True)
            layout.addWidget(intro)
        return view, layout

    def goto(self, index):
        self.pages.setCurrentIndex(index)
        for number, item in enumerate(self.nav):
            item.setChecked(number == index)

    def toggle_theme(self):
        app = QApplication.instance()
        theme = "dark" if app.property("theme") == "light" else "light"
        self.preferences.setValue("theme", theme)
        configure_appearance(app, theme)
        self.theme_button.setText("Light theme" if theme == "dark" else "Dark theme")
        self.draw_models()
        for row in range(self.recent_table.rowCount()):
            self.color_result(self.recent_table.item(row, 1))
        self.timeline.update()

    def make_spin(self, low, high, value, step=1):
        field = IntegerField()
        field.setRange(low, high)
        field.setSingleStep(step)
        field.setValue(value)
        field.setKeyboardTracking(False)
        return field

    def path_picker(self, field, action):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(field, 1)
        layout.addWidget(button("Browse…", action))
        return row

    def setting_caption(self, name, field, hint):
        caption = QWidget()
        row = QHBoxLayout(caption)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        text = label(name)
        text.setBuddy(field)
        row.addWidget(text)
        tool = QPushButton("?", objectName="hintButton")
        tool.clicked.connect(lambda: self.show_setting_hint(name, hint, tool))
        tool.setAccessibleName(f"Help for {name}")
        tool.setToolTip(hint)
        row.addWidget(tool)
        row.addStretch()
        field.setToolTip(hint)
        field.setAccessibleName(name)
        field.setAccessibleDescription(hint)
        self.setting_hints[field] = (name, hint)
        field.installEventFilter(self)
        if isinstance(field, (QSpinBox, QDoubleSpinBox)):
            editor = field.lineEdit()
            self.setting_hints[editor] = (name, hint)
            editor.installEventFilter(self)
        return caption

    def add_setting(self, form, name, field, hint):
        form.addRow(self.setting_caption(name, field, hint), field)

    def show_setting_hint(self, name, hint, anchor=None):
        if hasattr(self, "hint_text"):
            self.hint_title.setText(name)
            self.hint_text.setText(hint)
            if anchor is not None and not self.hint_panel.isVisible():
                QToolTip.showText(anchor.mapToGlobal(anchor.rect().bottomLeft()), hint, anchor)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "hint_panel"):
            self.hint_panel.setVisible(event.size().height() >= 820)
            for column in (3, 4):
                self.table.setColumnHidden(column, event.size().width() < 1100)

    def eventFilter(self, source, event):
        if event.type() == QEvent.Type.FocusIn and source in self.setting_hints:
            self.show_setting_hint(*self.setting_hints[source])
        preview = getattr(self, "preview_text", None)
        if preview is not None and source in (preview, preview.viewport()):
            if event.type() in (QEvent.Type.Wheel, QEvent.Type.MouseButtonPress) or (
                event.type() == QEvent.Type.KeyPress and event.key() in
                (Qt.Key.Key_PageDown, Qt.Key.Key_PageUp, Qt.Key.Key_Up, Qt.Key.Key_Down)
            ):
                self.pause_preview()
        return super().eventFilter(source, event)

    def models_page(self, models, output):
        view, layout = self.page("Benchmark setup", "")
        folder = QFrame(objectName="card")
        row = QHBoxLayout(folder)
        row.setContentsMargins(13, 9, 13, 9)
        row.addWidget(label("GGUF folder", "fieldTitle"))
        self.model_path = QLineEdit(str(models or ""))
        self.model_path.setPlaceholderText("Choose a directory with GGUF models")
        self.model_path.returnPressed.connect(self.start_scan)
        self.model_path.textChanged.connect(self.update_controls)
        row.addWidget(self.model_path, 1)
        self.model_browse = button("Browse…", self.browse_models)
        self.scan_button = button("Scan folder", self.start_scan)
        row.addWidget(self.model_browse)
        row.addWidget(self.scan_button)
        layout.addWidget(folder)

        summary = QFrame(objectName="systemStrip")
        facts = QHBoxLayout(summary)
        facts.setContentsMargins(13, 7, 13, 7)
        facts.setSpacing(18)
        self.overview = {}
        for key, title in (("cpu", "Processor"), ("ram", "System RAM"), ("gpu", "Graphics")):
            fact = QHBoxLayout()
            fact.setSpacing(8)
            fact.addWidget(label(title, "muted"))
            self.overview[key] = label("Checking…", "overviewValue")
            self.overview[key].setWordWrap(True)
            fact.addWidget(self.overview[key], 1)
            facts.addLayout(fact, 1 if key == "ram" else 2)
        layout.addWidget(summary)

        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self.model_library(), 1)
        body.addWidget(self.setup_panel())
        layout.addLayout(body, 1)

        action_bar = QFrame(objectName="actionBar")
        actions = QHBoxLayout(action_bar)
        actions.setContentsMargins(13, 8, 13, 8)
        actions.setSpacing(9)
        default_output = self.preferences.value("output_folder", str(Path.cwd() / "runs"), type=str)
        self.output_path = QLineEdit(str(output or default_output))
        self.output_path.textChanged.connect(self.update_controls)
        self.output_path.editingFinished.connect(self.refresh_saved_folder)
        self.output_path.setAccessibleName("Output folder")
        self.output_path.setToolTip("Saved run data, worker logs, and the offline HTML report go here.")
        actions.addWidget(label("Output folder", "fieldTitle"))
        self.output_picker = self.path_picker(self.output_path, self.browse_output)
        actions.addWidget(self.output_picker, 3)
        self.start_summary = label("Select an eligible model to start.", "muted")
        self.start_summary.setWordWrap(True)
        actions.addWidget(self.start_summary, 2)
        self.preflight_button = button("Preflight", self.preflight)
        self.resume_button = button("Resume…", self.resume_run)
        self.resume_button.setToolTip("Choose an original run.json after selecting the same models and settings.")
        actions.addWidget(self.preflight_button)
        actions.addWidget(self.resume_button)
        self.start_button = button("Start benchmark", self.start_run, "primary")
        actions.addWidget(self.start_button)
        layout.addWidget(action_bar)
        return view

    def model_library(self):
        library, pane = card("Model library")
        categories = QHBoxLayout()
        categories.setSpacing(4)
        self.category_buttons = QButtonGroup(self)
        self.category_buttons.setExclusive(True)
        for task, title in MODEL_CATEGORIES.items():
            tab = button(title, lambda checked, category=task: self.change_model_category(category), "setupTab")
            tab.setCheckable(True)
            self.category_buttons.addButton(tab)
            tab.setChecked(task == self.model_category)
            categories.addWidget(tab, 1)
            if task == "generation":
                tab.setToolTip("Text-generation GGUFs, including base and instruction-tuned models.")
            elif task == "all":
                tab.setToolTip("See the full folder and benchmark models from multiple categories together.")
        pane.addLayout(categories)
        summary = QHBoxLayout()
        self.model_count_text = label("Choose a GGUF folder to begin.", "muted")
        self.model_count_text.setWordWrap(True)
        summary.addWidget(self.model_count_text, 1)
        self.use_text_tests = button("Switch to Text", self.switch_to_text)
        self.use_text_tests.setToolTip("Use the full text decision suite with the same device and memory settings.")
        self.use_text_tests.hide()
        summary.addWidget(self.use_text_tests)
        pane.addLayout(summary)
        toolbar = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search by model or task")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.draw_models)
        toolbar.addWidget(self.search, 1)
        self.select_all = button("Select eligible", self.select_eligible)
        self.select_all.setToolTip("Select eligible models in this category that match the search.")
        self.clear = button("Clear selection", self.clear_selection)
        self.clear.setToolTip("Clear every selection in this category.")
        toolbar.addWidget(self.select_all)
        toolbar.addWidget(self.clear)
        pane.addLayout(toolbar)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Run", "Model file", "Task", "Quant", "Size", "Eligibility"])
        self.table.horizontalHeaderItem(0).setToolTip("Click this cell or press Space to include an eligible model.")
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setItemDelegate(ModelRowStyle(self.table))
        self.table.setWordWrap(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        headers = self.table.horizontalHeader()
        headers.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        headers.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        headers.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        for index, width in ((0, 64), (2, 88), (3, 73), (4, 76)):
            headers.setSectionResizeMode(index, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(index, width)
        self.table.itemChanged.connect(self.model_checked)
        self.table.currentCellChanged.connect(self.show_model)
        pane.addWidget(self.table, 1)
        self.metadata = label("Select a model row to inspect its metadata.", "metadata")
        self.metadata.setWordWrap(True)
        self.metadata.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.metadata.setMinimumHeight(51)
        pane.addWidget(self.metadata)
        return library

    def setup_panel(self):
        settings, layout = card("Run settings")
        settings.setFixedWidth(328)
        pages = QStackedWidget(objectName="settingsPages")
        tabs = QHBoxLayout()
        tabs.setSpacing(4)
        switches = []

        def switch(index):
            pages.setCurrentIndex(index)
            for position, item in enumerate(switches):
                item.setChecked(index == position)

        forms = []
        for index, name in enumerate(("Basics", "Advanced")):
            tab = button(name, lambda checked=False, ix=index: switch(ix), "setupTab")
            tab.setCheckable(True)
            switches.append(tab)
            tabs.addWidget(tab, 1)
            page = QWidget()
            form = QFormLayout(page)
            form.setContentsMargins(0, 3, 0, 2)
            form.setVerticalSpacing(5)
            form.setHorizontalSpacing(8)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            scroll = QScrollArea()
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            pages.addWidget(scroll)
            forms.append(form)
        switch(0)
        layout.addLayout(tabs)
        self.basic_settings, self.advanced_settings = basic, advanced = forms

        self.context = self.make_spin(1, 524288, 1024, 512)
        self.tokens = self.make_spin(1, 32768, 128, 32)
        self.batch = self.make_spin(1, 16384, 512, 64)
        self.threads = self.make_spin(1, os.cpu_count() or 1, min(8, os.cpu_count() or 1))
        self.consecutive = self.make_spin(0, 99, 2)
        self.independent = self.make_spin(0, 99, 2)
        self.json_tokens = self.make_spin(0, 32768, 0, 32)
        self.reasoning_tokens = self.make_spin(0, 32768, 0, 32)
        for field in (self.json_tokens, self.reasoning_tokens):
            field.setSpecialValueText("Default")
        self.retry_truncated = QCheckBox("Off")
        self.disable_thinking = QCheckBox("Off")
        for field in (self.retry_truncated, self.disable_thinking):
            field.toggled.connect(lambda checked, field=field: field.setText("On" if checked else "Off"))
        self.code_tokens = self.make_spin(1, 32768, 256, 32)
        self.timeout = self.make_spin(1, 7200, 180, 30)
        self.reserve = DecimalField()
        self.reserve.setRange(1, 65536)
        self.reserve.setValue(3)
        self.reserve.setSingleStep(0.5)
        self.reserve.setKeyboardTracking(False)
        self.reserve.setSuffix(" GiB")
        self.gpu_layers = self.make_spin(0, 200, 0)
        self.gpu_layers.setSpecialValueText("Auto")
        self.gpu_reserve = self.make_spin(256, 65536, 512, 128)
        self.gpu_reserve.setSuffix(" MiB")

        self.devices = QComboBox()
        for title, mode in (("CPU only", "cpu"), ("GPU only (CUDA)", "gpu"), ("CPU + GPU", "hybrid")):
            self.devices.addItem(title, mode)
        self.devices.model().item(1).setEnabled(False)
        self.devices.model().item(2).setEnabled(False)
        self.devices.currentIndexChanged.connect(self.schedule_admission)

        self.preset = QComboBox()
        self.preset.addItem("Custom", "custom")
        for key in planning.PRESETS:
            self.preset.addItem(key.capitalize(), key)
        self.preset.activated.connect(self.apply_preset)
        self.top = QComboBox()
        for value in (1, 3, 5):
            self.top.addItem(f"Top {value} + ties", value)
        self.challenge = QCheckBox("On")
        self.challenge.setChecked(True)
        self.challenge.toggled.connect(lambda on: self.challenge.setText("On" if on else "Off"))
        self.quality = QComboBox()
        self.load_quality_choices()
        self.quality.currentIndexChanged.connect(self.schedule_admission)
        self.speed = QCheckBox("Off")
        self.speed.toggled.connect(lambda checked: self.speed.setText("On" if checked else "Off"))
        self.include_persian = QCheckBox("Off")
        self.include_persian.toggled.connect(lambda checked: self.include_persian.setText("On" if checked else "Off"))
        self.paired_quality = QCheckBox("On")
        self.paired_quality.setChecked(True)
        self.paired_quality.toggled.connect(lambda checked: self.paired_quality.setText("On" if checked else "Off"))

        for name, field, hint in (
            ("Preset", self.preset, "Smoke checks one case. Quick screens. Balanced advances leaders. Thorough runs all questions. Performance measures speed only."),
            ("Device", self.devices, "Use system memory on CPU, verified CUDA placement on GPU, or split layers across both."),
            ("Context", self.context, "How much input and output the model can hold at once. Larger contexts use more memory."),
            ("Output tokens", self.tokens, "Maximum length of a generated answer. Tokens are pieces of words."),
            ("Quality tests", self.quality, "Choose what to score. Quick uses fewer questions. Off lets you run just the speed tests."),
            ("Finalists", self.top, "Advance this many models per language, profile and metric, including ties at the cutoff."),
            ("Search challenge", self.challenge, "Tests paraphrases, near misses and multiple relevant passages. Include Persian for both cross-language directions."),
            ("Compare examples", self.paired_quality, "Answer each quality question twice: once on its own and once with two worked examples. Turn this off for zero-shot only."),
            ("Include Persian", self.include_persian, "Adds 82 Instruct questions, 56 retrieval queries or 48 text decisions. Quick uses 16 Instruct or text decision cases. Image adds 16 Persian questions."),
            ("Speed tests", self.speed, "Measure throughput and latency with extra requests. With speed off, quality needs only one model load."),
            ("Consecutive runs", self.consecutive, "Repeat speed tests in one worker, keeping the model loaded between repeats."),
            ("Independent runs", self.independent, "Start a new worker and reload the model for each speed repeat."),
        ):
            self.add_setting(basic, name, field, hint)
        for name, field, hint in (
            ("Batch size", self.batch, "How many input tokens the runtime handles together. Larger batches can use more RAM."),
            ("CPU threads", self.threads, "How many CPU threads the runtime can use for inference."),
            ("RAM reserve", self.reserve, "Leave this much RAM available for the system. The worker stops if availability drops below it."),
            ("GPU layers", self.gpu_layers, "Auto chooses a layer count for each model using available VRAM and your reserve. Enter a number to set a manual limit."),
            ("VRAM reserve", self.gpu_reserve, "Graphics memory to leave available for the display and other apps."),
            ("JSON tokens", self.json_tokens, "Set a separate limit for JSON answers. Default uses Output tokens."),
            ("Reasoning tokens", self.reasoning_tokens, "Total answer limit for reasoning questions. Default uses Output tokens."),
            ("Retry capped", self.retry_truncated, "Retry failed answers that hit the limit once with up to twice the tokens. The first score stays official."),
            ("Disable thinking", self.disable_thinking, "Ask supported templates to skip reasoning. The runtime can ignore this request. Check the saved output."),
            ("Code tokens", self.code_tokens, "Maximum answer length for each programming question."),
            ("Timeout (s)", self.timeout, "Maximum wait for a model to load or an inference request to finish, in seconds."),
        ):
            self.add_setting(advanced, name, field, hint)

        for control in (self.speed, self.include_persian, self.paired_quality, self.challenge, self.retry_truncated):
            control.clicked.connect(lambda: self.preset.setCurrentIndex(0))
        self.quality.activated.connect(lambda: self.preset.setCurrentIndex(0))
        self.config_fields = [self.preset, self.top, self.challenge, self.devices, self.context, self.tokens, self.batch, self.threads, self.speed, self.consecutive,
                              self.independent, self.reserve, self.quality, self.paired_quality, self.include_persian, self.code_tokens, self.timeout,
                              self.json_tokens, self.reasoning_tokens, self.retry_truncated, self.disable_thinking,
                              self.gpu_layers, self.gpu_reserve]
        for field in (self.context, self.tokens, self.batch, self.reserve, self.gpu_layers, self.gpu_reserve):
            field.valueChanged.connect(self.schedule_admission)
        for field in (self.consecutive, self.independent):
            field.valueChanged.connect(self.update_controls)
        self.speed.toggled.connect(self.schedule_admission)
        self.include_persian.toggled.connect(self.update_controls)

        layout.addWidget(pages, 1)
        self.hint_panel = QFrame(objectName="hintPanel")
        help_layout = QVBoxLayout(self.hint_panel)
        help_layout.setContentsMargins(9, 7, 9, 8)
        help_layout.setSpacing(2)
        self.hint_title = label("Setting help", "fieldTitle")
        self.hint_text = label("Focus a field or select its ? button for an explanation.", "muted")
        self.hint_text.setWordWrap(True)
        self.hint_text.setMinimumHeight(68)
        self.hint_text.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        help_layout.addWidget(self.hint_title)
        help_layout.addWidget(self.hint_text)
        layout.addWidget(self.hint_panel)
        return settings

    def hardware_page(self):
        view, layout = self.page("Hardware", "Review the host and the runtime used by the benchmark.")
        top = QHBoxLayout()
        self.host_state = label("Detecting system resources…", "muted")
        top.addWidget(self.host_state, 1)
        self.refresh_host = button("Refresh detection", self.fetch_hardware)
        top.addWidget(self.refresh_host)
        layout.addLayout(top)
        hardware_card, stack = card("System inventory")
        self.hardware_table = QTableWidget(0, 2)
        self.hardware_table.setHorizontalHeaderLabels(["Component", "Detected value"])
        self.hardware_table.verticalHeader().hide()
        self.hardware_table.setAlternatingRowColors(True)
        self.hardware_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.hardware_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.hardware_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        stack.addWidget(self.hardware_table)
        layout.addWidget(hardware_card, 1)
        runtime_card, runtime_layout = card("llama.cpp executable", "Leave this blank to use the detected runtime.")
        self.runtime_path = QLineEdit(self.preferences.value("runtime_path", "", type=str))
        self.runtime_path.setPlaceholderText("Auto-detect llama-server")
        self.runtime_path.textChanged.connect(self.runtime_changed)
        self.runtime_path.editingFinished.connect(self.refresh_runtime)
        self.runtime_picker = self.path_picker(self.runtime_path, self.browse_runtime)
        runtime_layout.addWidget(self.runtime_picker)
        layout.addWidget(runtime_card)
        return view

    def benchmark_page(self):
        view, layout = self.page("Live benchmark", "Follow the current test and see results as each action finishes.")
        panel, stack = card("Now running")
        row = QHBoxLayout()
        self.live_model = label("Ready to run", "overviewValue")
        self.live_model.setWordWrap(True)
        row.addWidget(self.live_model, 1)
        self.live_elapsed = label("", "muted")
        row.addWidget(self.live_elapsed)
        self.snapshot = button("Partial report", self.partial_report)
        self.snapshot.setEnabled(False)
        row.addWidget(self.snapshot)
        self.stop = button("Stop run", self.stop_run, "danger")
        self.stop.setEnabled(False)
        row.addWidget(self.stop)
        stack.addLayout(row)
        self.live_phase = label("Select eligible models in the Models tab.", "currentStep")
        self.live_phase.setWordWrap(True)
        stack.addWidget(self.live_phase)
        self.live_detail = label("", "muted")
        self.live_detail.setWordWrap(True)
        stack.addWidget(self.live_detail)
        self.progress = QProgressBar()
        self.progress.setFormat("%v / %m models finished")
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        stack.addWidget(self.progress)
        layout.addWidget(panel)

        middle = QHBoxLayout()
        preview, preview_layout = card("Output preview")
        preview_heading = QHBoxLayout()
        self.preview_title = label("Waiting for a run", "fieldTitle")
        self.preview_title.setWordWrap(True)
        self.follow_live = button("Pause live", self.toggle_preview)
        self.follow_live.setEnabled(False)
        preview_heading.addWidget(self.preview_title, 1)
        preview_heading.addWidget(self.follow_live)
        preview_layout.addLayout(preview_heading)
        self.preview_input = label("", "muted")
        self.preview_input.setWordWrap(True)
        preview_layout.addWidget(self.preview_input)
        self.preview_expected = label("", "expectedAnswer")
        self.preview_expected.setWordWrap(True)
        self.preview_expected.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.preview_expected.hide()
        preview_layout.addWidget(self.preview_expected)
        self.preview_source = label("", "muted")
        self.preview_source.hide()
        preview_layout.addWidget(self.preview_source)
        self.preview_text = QPlainTextEdit()
        self.preview_text.setReadOnly(True)
        self.preview_text.setPlaceholderText("Generated text and embedding details will appear here.")
        self.preview_text.setMinimumHeight(83)
        self.preview_text.installEventFilter(self)
        self.preview_text.viewport().installEventFilter(self)
        self.preview_text.verticalScrollBar().sliderPressed.connect(self.pause_preview)
        self.preview_text.verticalScrollBar().actionTriggered.connect(self.pause_preview)
        preview_layout.addWidget(self.preview_text, 1)
        self.following_preview = True
        self.live_preview = ("Waiting for a run", "", "", "")
        self.previous_preview = None
        middle.addWidget(preview, 5)

        recent, recent_layout = card("Recent results")
        self.recent_table = QTableWidget(0, 3)
        self.recent_table.setHorizontalHeaderLabels(["Action", "Result", "Details"])
        self.recent_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.recent_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.recent_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.recent_table.setAlternatingRowColors(True)
        self.recent_table.setShowGrid(False)
        self.recent_table.verticalHeader().hide()
        self.recent_table.verticalHeader().setDefaultSectionSize(28)
        columns = self.recent_table.horizontalHeader()
        columns.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        columns.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        columns.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.recent_table.itemSelectionChanged.connect(self.show_recent_preview)
        recent_layout.addWidget(self.recent_table, 1)
        tip = label("Select a result to inspect it.", "muted")
        recent_layout.addWidget(tip)
        middle.addWidget(recent, 6)
        layout.addLayout(middle, 4)

        bottom = QHBoxLayout()
        telemetry, graph = card("Resource usage", "Teal: CPU %  ·  Purple: available RAM %  ·  Orange: GPU %")
        self.timeline = Timeline()
        self.timeline.setMinimumHeight(116)
        graph.addWidget(self.timeline, 1)
        self.live_metrics = label("CPU utilization —   ·   Available RAM —   ·   Worker RSS —", "muted")
        self.live_metrics.setWordWrap(True)
        graph.addWidget(self.live_metrics)
        bottom.addWidget(telemetry, 5)
        events, log_layout = card("Run activity")
        self.activity = QPlainTextEdit()
        self.activity.setReadOnly(True)
        self.activity.document().setMaximumBlockCount(400)
        log_layout.addWidget(self.activity, 1)
        bottom.addWidget(events, 6)
        layout.addLayout(bottom, 3)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidgetResizable(True)
        scroll.setWidget(view)
        return scroll

    def results_page(self):
        view, layout = self.page("Results", "Open the latest report or combine existing run files into one offline HTML report.")
        create, stack = card("Saved benchmark runs")
        self.result_status = label("Run a benchmark or load existing run.json files.", "muted")
        self.result_status.setWordWrap(True)
        stack.addWidget(self.result_status)
        self.result_table = QTableWidget(0, 4)
        self.result_table.setHorizontalHeaderLabels(["Run data", "Configuration", "Models", "Outcomes"])
        self.result_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.result_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.result_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.result_table.verticalHeader().hide()
        self.result_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.result_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.result_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.result_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.result_table.itemSelectionChanged.connect(self.update_controls)
        self.result_table.itemDoubleClicked.connect(lambda _: self.open_selected_result())
        stack.addWidget(self.result_table, 1)
        actions = QHBoxLayout()
        self.add_results = button("Add run data…", self.browse_results)
        self.build_report = button("Build combined report…", self.choose_report_target)
        self.open_report_button = button("Open latest report", self.open_report)
        self.open_selected_button = button("Open selected report", self.open_selected_result, "primary")
        self.refresh_results_button = button("Refresh list", self.refresh_saved_folder)
        actions.addWidget(self.refresh_results_button)
        actions.addWidget(self.add_results)
        actions.addWidget(self.build_report)
        actions.addStretch()
        actions.addWidget(self.open_report_button)
        actions.addWidget(self.open_selected_button)
        stack.addLayout(actions)
        self.latest_report = None
        layout.addWidget(create, 1)
        return view

    def browse_models(self):
        selected = QFileDialog.getExistingDirectory(self, "Choose GGUF model folder", self.model_path.text())
        if selected:
            self.model_path.setText(selected)
            self.start_scan()

    def browse_output(self):
        selected = QFileDialog.getExistingDirectory(self, "Choose the run output folder", self.output_path.text())
        if selected:
            self.output_path.setText(selected)
            self.refresh_saved_folder()

    def browse_runtime(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Choose llama-server")
        if filename:
            self.runtime_path.setText(filename)
            self.refresh_runtime()

    def refresh_runtime(self):
        if not self.running and self.hardware_job is None:
            self.fetch_hardware()

    def runtime_changed(self):
        resolved = self.resolve_runtime()
        cuda = self.host.get("cuda") if resolved == self.host.get("runtime_path") else None
        self.runtime_badge.setText("CUDA ready" if cuda else "CPU runtime ready" if resolved else "Runtime unavailable")
        self.runtime_badge.setToolTip(resolved or "Choose a llama-server executable in Hardware.")
        for index in (1, 2):
            self.devices.model().item(index).setEnabled(bool(cuda))
        if not cuda and self.devices.currentIndex() != 0:
            self.devices.setCurrentIndex(0)
        self.update_controls()

    def resolve_runtime(self):
        override = self.runtime_path.text().strip()
        if not override:
            return self.host.get("runtime_path") if not self.host.get("runtime_override") else None
        return hardware.find_runtime(override)

    def fetch_hardware(self):
        self.refresh_host.setEnabled(False)
        override = self.runtime_path.text().strip()
        self.detecting_override = override
        self.hardware_job = Command(self, ["hardware", *(("--runtime", override) if override else ())])
        self.hardware_job.done.connect(self.hardware_done)
        self.hardware_job.start()

    def hardware_done(self, status, data, error):
        self.hardware_job = None
        self.refresh_host.setEnabled(True)
        if status:
            self.host_state.setText(error or "Hardware detection failed.")
            return
        try:
            self.host = json.loads(data)
        except (ValueError, UnicodeError):
            self.host_state.setText("Invalid hardware response.")
            return
        info = self.host
        info["runtime_override"] = getattr(self, "detecting_override", "")
        if info.get("runtime_version") and info.get("runtime_path") == self.resolve_runtime():
            self.preferences.setValue("runtime_path", self.runtime_path.text().strip())
        ram = info.get("memory", {})
        devices = info.get("gpus", [])
        display = info.get("display_devices", [])
        display_names = [name for row in display for name in re.findall(r"\[([^\]]+)\]", row)]
        graphics = ", ".join(gpu["name"] for gpu in devices)
        if not graphics:
            graphics = f"{display_names[-1]} · driver unavailable" if display_names else "Unavailable"
        cpu = info.get("cpu") or info.get("architecture") or "Unknown processor"
        compact_cpu = cpu.split(" @", 1)[0].replace("(R)", "").replace("(TM)", "")
        self.overview["cpu"].setText(compact_cpu)
        self.overview["ram"].setText(gib(ram.get("total")))
        self.overview["gpu"].setText(graphics)
        self.overview["gpu"].setToolTip("\n".join(display))
        self.timeline.total_ram = ram.get("total")
        rows = [("Computer", info.get("host")), ("Operating system", info.get("os")),
                ("Architecture", info.get("architecture")), ("CPU", cpu),
                ("Physical cores", info.get("cores")), ("Logical threads", info.get("threads")),
                ("Reported max CPU clock (MHz)", info.get("cpu_max_mhz")),
                ("Installed RAM", gib(ram.get("total"))), ("Available RAM at detection", gib(ram.get("available"))),
                ("Swap", gib(ram.get("swap_total"))), ("llama.cpp detected path", info.get("runtime_path")),
                ("Runtime build", info.get("runtime_version") or "Unknown"),
                ("GPU placement", info["cuda"]["device"] if info.get("cuda") else "No CUDA device verified")]
        rows.extend(("Display device", item) for item in display)
        rows.extend((f"GPU {gpu['index']}", f"{gpu['name']} · {gib(gpu['total'])} VRAM · "
                     f"{gib(gpu['available'])} free · Driver {gpu['driver']}") for gpu in devices)
        self.hardware_table.setRowCount(len(rows))
        for index, (name, value) in enumerate(rows):
            self.hardware_table.setItem(index, 0, QTableWidgetItem(name))
            item = QTableWidgetItem(str(value if value is not None else "—"))
            item.setToolTip(item.text())
            self.hardware_table.setItem(index, 1, item)
        self.host_state.setText("CUDA ready. Choose a placement mode in Models." if info.get("cuda") else "Current placement: CPU only.")
        self.runtime_changed()
        self.refresh_admission()

    def settings(self):
        return {"mode": self.devices.currentData(), "context": self.context.value(), "tokens": self.tokens.value(),
                "batch": self.batch.value(), "reserve_bytes": int(self.reserve.value() * hardware.GIB),
                "gpu_layers": self.gpu_layers.value() or "auto", "quality_scope": self.quality.currentData(),
                "gpu_reserve_bytes": self.gpu_reserve.value() * hardware.MIB}

    def settings_args(self):
        return ["--context", str(self.context.value()), "--tokens", str(self.tokens.value()),
                "--batch", str(self.batch.value()), "--reserve-gib", str(self.reserve.value()),
                "--mode", self.devices.currentData(), "--gpu-layers", str(self.gpu_layers.value() or "auto"),
                "--gpu-reserve-mib", str(self.gpu_reserve.value())]

    def start_scan(self):
        if self.scanning or self.running:
            return
        directory = Path(self.model_path.text().strip()).expanduser()
        if not self.model_path.text().strip() or not directory.is_dir():
            self.footer.setText("Choose an existing GGUF folder.")
            return
        directory = directory.resolve()
        if getattr(self, "scanned_folder", None) != directory:
            self.selected.clear()
        self.scanned_folder = None
        self.scanning = True
        self.footer.setText(f"Scanning {directory}…")
        self.update_controls()
        override = self.runtime_path.text().strip()
        self.scan_job = Command(self, ["scan", str(directory), "--json", *self.settings_args(),
                                       *(("--runtime", override) if override else ())])
        self.scan_job.done.connect(lambda status, data, error: self.scan_done(directory, status, data, error))
        self.scan_job.start()

    def scan_done(self, directory, status, data, error):
        self.scan_job = None
        self.scanning = False
        if status:
            self.models = []
            self.by_id = {}
            self.metadata.setText("Model metadata is unavailable.")
            self.footer.setText(error or "Model scan failed.")
            self.draw_models()
            return
        try:
            self.models = json.loads(data)
        except (ValueError, UnicodeError):
            self.models = []
            self.by_id = {}
            self.footer.setText("Invalid model inventory response.")
            self.draw_models()
            return
        self.scanned_folder = directory
        self.preferences.setValue("model_folder", str(directory))
        self.by_id = {model["id"]: model for model in self.models}
        self.selected.intersection_update(self.by_id)
        self.refresh_admission()
        if not self.models:
            self.footer.setText(f"No GGUF files found in {directory}.")

    def schedule_admission(self):
        self.update_controls()
        self.refresh_timer.start()

    def refresh_visible_admission(self):
        if not self.reporting and self.pages.currentIndex() == 0 and self.scanned_models_folder_is_current():
            self.refresh_admission(force_redraw=False)

    def refresh_admission(self, *, force_redraw=True):
        if self.running or self.scanning:
            return
        self.can_switch_to_text = False
        if not self.models:
            self.update_controls()
            return
        changed = force_redraw
        try:
            available = hardware.memory()["available"]
        except (OSError, KeyError, ValueError) as exc:
            self.footer.setText(f"RAM detection failed: {exc}")
            for model in self.models:
                changed |= model["eligibility"] != "RAM availability could not be verified."
                model.update(eligibility="RAM availability could not be verified.", estimate_bytes=None,
                             planned_gpu_layers=None)
        else:
            current = self.settings()
            current["runtime_version"] = self.host.get("runtime_version")
            gpu = self.host.get("cuda")
            for model in self.models:
                estimate, reason = hardware.admission(model, current, available, gpu)
                if not reason and not self.speed_enabled() and model["task"] == "generation" and not model.get("chat_template"):
                    reason = "Quality requires a native chat template. This model can run speed tests."
                planned = (hardware.hybrid_layer_plan(model, current, estimate, gpu)
                           if reason is None and current["mode"] == "hybrid" else None)
                state = {"eligibility": reason or "eligible", "estimate_bytes": estimate, "planned_gpu_layers": planned}
                changed |= any(model.get(key) != value for key, value in state.items())
                model.update(state)
            models = self.category_models()
            eligible = sum(model["eligibility"] == "eligible" for model in models)
            budget = max(0, available - current["reserve_bytes"])
            suffix = f" · {gib(gpu['available'])} VRAM at detection" if gpu and current["mode"] != "cpu" else ""
            self.footer.setText(f"{eligible} of {len(models)} eligible · {gib(available)} RAM available · "
                                f"{gib(budget)} for the model after reserve{suffix}")
            if self.model_category == "decision" and current["quality_scope"] in IMAGE_SCOPES and not eligible:
                text_settings = current | {"quality_scope": "full"}
                self.can_switch_to_text = any(hardware.admission(model, text_settings, available, gpu)[1] is None
                                              for model in models)
        if changed:
            self.draw_models()
        else:
            self.update_controls()

    def load_quality_choices(self):
        self.quality.blockSignals(True)
        self.quality.clear()
        for title, scope in QUALITY_OPTIONS[self.model_category]:
            self.quality.addItem(title, scope)
            hint = {
                "image": "Score 16 labeled images. Requires d1-2B with its local vision projector.",
                "both": "Score 32 text questions and 16 labeled images with one model load. Requires a vision projector.",
                "shortlist": "Screen with 16 questions, then advance overall, JSON and programming leaders in each language.",
            }.get(scope)
            if hint:
                self.quality.setItemData(self.quality.count() - 1, hint, Qt.ItemDataRole.ToolTipRole)
        index = self.quality.findData(self.quality_choices.get(self.model_category, "full"))
        self.quality.setCurrentIndex(max(0, index))
        self.quality.blockSignals(False)

    def apply_preset(self, index):
        key = self.preset.itemData(index)
        if key == "custom":
            return
        scope, speed = planning.PRESETS[key]
        if self.quality.findData(scope) < 0:
            scope = "quick" if scope == "shortlist" and self.model_category == "decision" else "full"
        self.quality.setCurrentIndex(self.quality.findData(scope))
        self.speed.setChecked(speed)
        self.paired_quality.setChecked(key != "smoke")
        self.challenge.setChecked(key != "smoke")
        if key == "smoke":
            self.include_persian.setChecked(False)
            self.retry_truncated.setChecked(False)
        self.refresh_admission()

    def speed_enabled(self):
        return self.speed.isChecked() and self.quality.currentData() not in IMAGE_SCOPES

    def switch_to_text(self):
        self.quality.setCurrentIndex(self.quality.findData("full"))
        self.refresh_timer.stop()
        self.refresh_admission()

    def change_model_category(self, task):
        if self.model_category == task:
            return
        self.quality_choices[self.model_category] = self.quality.currentData()
        self.model_category = task
        self.preset.setCurrentIndex(0)
        self.load_quality_choices()
        self.show_setting_hint("Setting help", "Focus a field or select its ? button for an explanation.")
        if self.models:
            self.refresh_admission()
        else:
            self.draw_models()

    def category_models(self):
        if self.model_category == "all":
            return self.models
        return [model for model in self.models if model.get("task") == self.model_category]

    def visible_models(self):
        term = self.search.text().strip().casefold()
        if not term:
            return self.category_models()
        matches = []
        for model in self.category_models():
            task = model.get("task", "")
            names = f"{model['id']} {model.get('name', '')} {task} {MODEL_CATEGORIES.get(task, '')}"
            if term in names.casefold():
                matches.append(model)
        return matches

    def draw_models(self):
        focus = self.table.item(self.table.currentRow(), 0)
        previous = focus.data(Qt.ItemDataRole.UserRole) if focus else None
        matches = self.visible_models()
        self.table.blockSignals(True)
        self.table.clearContents()
        self.table.setRowCount(len(matches))
        current = -1
        for row, model in enumerate(matches):
            reason = model["eligibility"]
            ready = reason == "eligible"
            eligibility = "Ready"
            if ready and model.get("planned_gpu_layers") is not None:
                eligibility = f"{model['planned_gpu_layers']} GPU layers"
            if not ready:
                if reason.startswith("Incompatible runtime"):
                    eligibility = "Runtime mismatch"
                elif "VRAM" in reason:
                    eligibility = "VRAM limit"
                elif "RAM reserve" in reason:
                    eligibility = "RAM limit"
                elif "context" in reason:
                    eligibility = "Context limit"
                elif model.get("decision_reason") and "qev" in model["decision_reason"]:
                    eligibility = "Needs qev"
                elif self.quality.currentData() in IMAGE_SCOPES and reason.startswith("image decisions require"):
                    eligibility = "No vision support"
                else:
                    eligibility = "Unavailable"
            values = ["", model["id"], (model.get("task") or "—").capitalize(),
                      model.get("quantization") or "—", gib(model.get("size_bytes")), eligibility]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(reason if column in (0, 5) and not ready else
                                "Include this model in the benchmark" if column == 0 else value)
                item.setData(Qt.ItemDataRole.UserRole + 1, not ready)
                flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                if column == 0:
                    item.setData(Qt.ItemDataRole.UserRole, model["id"])
                    if ready:
                        flags |= Qt.ItemFlag.ItemIsUserCheckable
                    item.setCheckState(Qt.CheckState.Checked if ready and model["id"] in self.selected else Qt.CheckState.Unchecked)
                    if model["id"] == previous:
                        current = row
                item.setFlags(flags)
                if not ready:
                    item.setForeground(theme_color("blocked_text"))
                    item.setBackground(theme_color("blocked"))
                elif column == 5:
                    item.setForeground(theme_color("success"))
                self.table.setItem(row, column, item)
        if current >= 0:
            self.table.setCurrentCell(current, 0)
        self.table.blockSignals(False)
        self.show_model(current)
        self.update_controls()

    def show_model(self, row, *_):
        item = self.table.item(row, 0) if row >= 0 else None
        model = self.by_id.get(item.data(Qt.ItemDataRole.UserRole)) if item else None
        if not model:
            self.metadata.setText("Select a model row to inspect its metadata.")
            self.metadata.setToolTip("")
            return
        if model.get("error"):
            self.metadata.setText(model["error"])
            self.metadata.setToolTip(model["error"])
            return
        parameters = model.get("parameters", 0)
        details = [model.get("name", model["id"]), model.get("architecture", "—"),
                   f"GGUF v{model.get('gguf_version', '—')}", f"{parameters:,} parameters",
                   (f"{model['quantization']} · {gib(model.get('size_bytes'))}" if model.get("quantization")
                    else gib(model.get("size_bytes"))),
                   f"Native context {model.get('context') or 'unknown'}",
                   f"Estimated RAM {gib(model.get('estimate_bytes'))}"]
        if projector := model.get("vision_projector"):
            details.append(f"Vision projector {projector['quantization']} · {gib(projector['size_bytes'])}")
        if model["task"] == "embedding":
            details.append(f"Model width {model.get('width') or 'unknown'}")
        if model.get("planned_gpu_layers") is not None:
            details.append(f"Planned GPU layers {model['planned_gpu_layers']}/{model['blocks']}")
        if model.get("shards", 1) > 1:
            details.append(f"{model['shards']} shards")
        reason = model.get("eligibility")
        description = "  ·  ".join(details)
        if reason and reason != "eligible":
            description = f"{reason[:1].upper()}{reason[1:]}.\n{description}"
        self.metadata.setText(description)
        self.metadata.setToolTip(description)

    def model_checked(self, item):
        if item.column() != 0:
            return
        model_id = item.data(Qt.ItemDataRole.UserRole)
        if item.checkState() == Qt.CheckState.Checked:
            self.selected.add(model_id)
        else:
            self.selected.discard(model_id)
        self.update_controls()

    def select_eligible(self):
        self.selected.update(model["id"] for model in self.visible_models() if model["eligibility"] == "eligible")
        self.draw_models()

    def clear_selection(self):
        self.selected.difference_update(model["id"] for model in self.category_models())
        self.draw_models()

    def runnable(self):
        return [model["id"] for model in self.category_models()
                if model["id"] in self.selected and model["eligibility"] == "eligible"]

    def scanned_models_folder_is_current(self):
        current = self.model_path.text().strip()
        try:
            return bool(current and Path(current).expanduser().resolve() == getattr(self, "scanned_folder", None))
        except (OSError, RuntimeError):
            return False

    def update_controls(self):
        if not hasattr(self, "start_button") or not hasattr(self, "latest_report"):
            return
        active = self.running or self.scanning
        current = self.model_path.text().strip()
        same_folder = self.scanned_models_folder_is_current()
        chosen = self.runnable()
        models = self.category_models()
        visible = self.visible_models()
        eligible = sum(model["eligibility"] == "eligible" for model in models)
        visible_eligible = any(model["eligibility"] == "eligible" for model in visible)
        if self.models:
            shown = f"{len(visible)} of {len(models)} shown" if len(visible) != len(models) else f"{len(models)} models"
            self.model_count_text.setText(f"{shown} · {eligible} eligible in tab · {len(chosen)} selected for run")
        else:
            self.model_count_text.setText("Choose a GGUF folder to begin.")
        self.model_path.setEnabled(not active)
        self.model_browse.setEnabled(not active)
        self.scan_button.setEnabled(not active and bool(current))
        self.table.setEnabled(not active and bool(same_folder))
        for tab in self.category_buttons.buttons():
            tab.setEnabled(not active)
        self.use_text_tests.setVisible(not active and same_folder and self.can_switch_to_text
                                      and self.quality.currentData() in IMAGE_SCOPES)
        self.select_all.setEnabled(not active and same_folder and visible_eligible)
        self.clear.setEnabled(not active and any(model["id"] in self.selected for model in models))
        for field in self.config_fields:
            field.setEnabled(not self.running)
        image = self.quality.currentData() in IMAGE_SCOPES
        generation = self.model_category in {"generation", "all"}
        quality = self.quality.currentData() != "off"
        self.basic_settings.setRowVisible(self.top, generation and self.quality.currentData() == "shortlist")
        self.basic_settings.setRowVisible(self.challenge, self.model_category in {"embedding", "all"} and quality)
        self.basic_settings.setRowVisible(self.tokens, generation)
        self.basic_settings.setRowVisible(self.paired_quality, generation and quality)
        for field in (self.code_tokens, self.json_tokens, self.reasoning_tokens, self.retry_truncated, self.disable_thinking):
            self.advanced_settings.setRowVisible(field, generation and quality)
        self.basic_settings.setRowVisible(self.speed, not image)
        speed = self.speed_enabled()
        self.basic_settings.setRowVisible(self.consecutive, speed)
        self.basic_settings.setRowVisible(self.independent, speed)
        self.advanced_settings.setRowVisible(self.gpu_layers, self.devices.currentData() == "hybrid")
        self.advanced_settings.setRowVisible(self.gpu_reserve, self.devices.currentData() != "cpu")
        self.output_picker.setEnabled(not self.running)
        self.runtime_picker.setEnabled(not self.running)
        repeats = self.consecutive.value() + self.independent.value()
        runtime_ok = bool(self.resolve_runtime())
        blocked = ("Benchmark running" if self.running else
                   "Scanning model files" if self.scanning else
                   "Building a report" if self.reporting else
                   "Scan a model folder to start" if not same_folder else
                   "Choose llama-server in Hardware" if not runtime_ok else
                   "No models fit these settings in this tab" if not eligible else
                   "Select an eligible model to start" if not chosen else
                   "Enable quality tests or speed tests" if not (quality or speed) else
                   "Set at least one speed repeat" if speed and not repeats else
                   "Choose an output folder" if not self.output_path.text().strip() else "")
        self.preflight_button.setEnabled(not blocked)
        self.resume_button.setEnabled(not blocked)
        self.start_button.setEnabled(not blocked)
        self.start_button.setToolTip(blocked)
        workloads = [self.quality.currentText()] if quality else []
        if speed:
            workloads.append(f"{repeats} speed repeats")
        summary = " + ".join(workloads)
        if self.include_persian.isChecked():
            scope = self.quality.currentData()
            counts = {"generation": {"full": "82", "quick": "16", "shortlist": "16 → 82"},
                      "decision": {"full": "48", "quick": "16", "image": "16", "both": "48 + 16"},
                      "embedding": {"full": "56"}}
            count = counts.get(self.model_category, {}).get(scope)
            summary += " · Persian " + (count if count else "included")
        self.start_summary.setText(blocked or f"{MODEL_CATEGORIES[self.model_category]} · {len(chosen)} selected · {summary}")
        self.build_report.setEnabled(not self.reporting and not self.running and bool(self.result_table.selectedItems()))
        self.open_report_button.setEnabled(self.latest_report is not None)
        self.open_selected_button.setEnabled(
            not self.reporting and not self.running and len(self.result_table.selectionModel().selectedRows()) == 1)

    def preflight(self):
        if not self.start_button.isEnabled():
            return
        args = self.run_arguments(self.runnable(), self.resolve_runtime(), Path(self.output_path.text()).expanduser())
        self.reporting = True
        self.update_controls()
        self.footer.setText("Checking the selection and reading file hashes without loading models…")
        command = Command(self, [*args, "--preflight-only"])
        command.done.connect(self.preflight_done)
        command.start()

    def preflight_done(self, status, data, error):
        self.reporting = False
        self.update_controls()
        if self.closing:
            self.close()
            return
        if status:
            self.footer.setText(error or "Preflight failed")
            return
        result = json.loads(data)
        description = (f"{result['eligible']} eligible, unique files out of {result['models']} selected"
                       f"\n{result['gpu'] or 'CPU'} · {gib(result['disk_free'])} free disk"
                       f"\nRough estimate {result['estimate_s']/60:.1f} minutes before retries or finalist rounds."
                       "\nActual token counts and loading require a live worker.")
        self.footer.setText(description.splitlines()[0])
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Benchmark preflight")
        dialog.setText(description)
        dialog.setInformativeText(f"{len(result['issues'])} warnings · Open details for the runtime and checks.")
        dialog.setDetailedText("\n".join([result["runtime"], *result["issues"]]))
        dialog.exec()

    def resume_run(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Resume using the same selection and settings",
                                                  self.output_path.text(), "Original checkpoint (run.json)")
        if filename:
            self.start_run(resume=Path(filename).parent)

    def partial_report(self):
        path = self.run_dir / "run.json"
        if not path.is_file():
            self.footer.setText("Waiting for the first checkpoint.")
            return
        self.snapshot.setEnabled(False)
        target = self.run_dir / "partial-report.html"
        command = Command(self, ["report", str(path), "--out", str(target)])
        def ready(status, _, error):
            self.snapshot.setEnabled(self.running)
            if status:
                self.footer.setText(error)
            else:
                self.launch_report(target)
        command.done.connect(ready)
        command.start()

    def start_run(self, checked=False, *, resume=None):
        self.refresh_timer.stop()
        self.refresh_admission()
        if not self.start_button.isEnabled():
            return
        chosen = self.runnable()
        try:
            base = Path(self.output_path.text().strip()).expanduser().resolve()
        except (OSError, RuntimeError) as exc:
            self.footer.setText(f"Could not use the output folder: {exc}")
            return
        name = f"run-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        runtime = self.resolve_runtime()
        if runtime is None:
            self.footer.setText("The selected llama-server executable is unavailable.")
            return
        self.run_dir = resume or base / name
        try:
            self.run_dir.mkdir(parents=True, exist_ok=bool(resume))
        except OSError as exc:
            self.footer.setText(f"Could not create the run folder: {exc}")
            return
        self.cancel_file = self.run_dir / ".cancel"
        self.timeline.reset()
        self.last_gpu_reading = ""
        self.activity.clear()
        self.recent_table.setRowCount(0)
        self.previous_preview = None
        self.resume_preview()
        self.current_action = ""
        self.current_input = ""
        self.update_preview("Waiting for the runtime", "", "")
        self.progress.setRange(0, len(chosen))
        self.progress.setValue(0)
        self.live_model.setText("Starting benchmark…")
        self.run_started_at = time.monotonic()
        self.set_step("Checking the selected models and runtime")
        self.elapsed_timer.start()
        self.live_metrics.setText("CPU utilization —   ·   Available RAM —   ·   Worker RSS —")
        self.running = True
        self.follow_live.setEnabled(True)
        self.stop.setEnabled(True)
        self.snapshot.setEnabled(True)
        self.eta = None
        if resume:
            self.cancel_file = self.run_dir / f".cancel-{uuid.uuid4().hex}"
        self.footer.setText(f"Run data will be saved in {self.run_dir}")
        self.goto(2)
        self.update_controls()
        arguments = self.run_arguments(chosen, runtime, self.run_dir)
        arguments.extend(["--events", "--cancel-file", str(self.cancel_file)])
        if resume:
            arguments.append("--resume")
        command = Command(self, arguments, events=True)
        command.received.connect(self.run_event)
        command.done.connect(self.run_done)
        command.start()

    def run_arguments(self, chosen, runtime, output):
        arguments = [
            "run", str(self.scanned_folder), "--out", str(output), "--runtime", runtime,
            *self.settings_args(),
            "--threads", str(self.threads.value()), "--consecutive", str(self.consecutive.value()),
            "--independent", str(self.independent.value()), "--code-tokens", str(self.code_tokens.value()),
            "--timeout", str(self.timeout.value()), "--quality" if (self.quality.currentData() != "off") else "--no-quality",
            "--speed" if self.speed_enabled() else "--no-speed",
        ]
        if self.quality.currentData() == "quick":
            arguments.append("--quick-quality")
        elif self.quality.currentData() == "shortlist":
            arguments.extend(["--quick-then-full", "--top", str(self.top.currentData())])
        elif self.quality.currentData() == "image":
            arguments.append("--image-decisions")
        elif self.quality.currentData() == "both":
            arguments.append("--text-and-image-decisions")
        if (self.model_category in {"generation", "all"} and self.quality.currentData() != "off"
                and not self.paired_quality.isChecked()):
            arguments.append("--zero-shot")
        if self.include_persian.isChecked():
            arguments.append("--persian")
        if self.model_category in {"generation", "all"} and self.quality.currentData() != "off":
            for field, flag in ((self.json_tokens, "--json-tokens"), (self.reasoning_tokens, "--reasoning-tokens")):
                if field.value():
                    arguments.extend([flag, str(field.value())])
            if self.retry_truncated.isChecked():
                arguments.append("--retry-truncated")
            if self.disable_thinking.isChecked():
                arguments.append("--disable-thinking")
        if self.preset.currentData() == "smoke":
            arguments.extend(["--preset", "smoke"])
        if self.model_category == "embedding" and not self.challenge.isChecked():
            arguments.append("--basic-retrieval")
        for model in chosen:
            arguments.extend(["--model-id", model])
        return arguments

    def update_elapsed(self):
        if self.run_started_at is None:
            self.live_elapsed.clear()
            return

        def clock(seconds):
            minutes, seconds = divmod(int(seconds), 60)
            return f"{minutes:02}:{seconds:02}"

        now = time.monotonic()
        elapsed = clock(now - self.run_started_at)
        if self.running and self.action_started_at is not None:
            elapsed += f" total  ·  {clock(now - self.action_started_at)} this step"
        else:
            elapsed += " total"
        if self.running and getattr(self, "eta", None):
            elapsed += " · ~" + clock(max(0, self.eta-now)) + " left in stage"
        self.live_elapsed.setText(elapsed)

    def set_step(self, title, detail=""):
        self.live_phase.setText(title)
        self.live_detail.setText(detail)
        self.action_started_at = time.monotonic()
        self.update_elapsed()

    def update_preview(self, title, prompt, output, expected=""):
        self.live_preview = (title, prompt, output, expected)
        if self.following_preview:
            self.render_preview(*self.live_preview)

    def publish_preview(self, title, prompt, output, expected=""):
        self.previous_preview = (title, output)
        self.update_preview(title, prompt, output, expected)

    def render_preview(self, title, prompt, output, expected=""):
        self.preview_title.setText(title)
        compact = " ".join(prompt.split())
        self.preview_input.setText("Input · " + compact[:145] + ("…" if len(compact) > 145 else ""))
        self.preview_input.setToolTip(prompt)
        self.preview_input.setVisible(bool(prompt))
        self.preview_expected.setText(expected)
        self.preview_expected.setToolTip(expected)
        self.preview_expected.setVisible(bool(expected))
        show_previous = self.following_preview and not output and self.previous_preview is not None
        self.preview_source.setVisible(show_previous)
        if show_previous:
            previous_action, output = self.previous_preview
            self.preview_source.setText(f"Previous result · {previous_action}")
        self.preview_text.setPlainText(output)

    def pause_preview(self):
        if self.running and self.following_preview:
            self.following_preview = False
            self.follow_live.setText("Return to live")
            self.follow_live.setEnabled(True)

    def toggle_preview(self):
        if self.following_preview:
            self.pause_preview()
        else:
            self.resume_preview()

    def resume_preview(self):
        self.following_preview = True
        self.recent_table.clearSelection()
        self.follow_live.setText("Pause live")
        self.follow_live.setEnabled(self.running)
        self.render_preview(*self.live_preview)

    def show_recent_preview(self):
        rows = self.recent_table.selectionModel().selectedRows()
        if not rows:
            return
        item = self.recent_table.item(rows[0].row(), 0)
        if item is not None:
            payload = item.data(Qt.ItemDataRole.UserRole)
            if payload:
                self.following_preview = False
                self.follow_live.setText("Return to live")
                self.follow_live.setEnabled(True)
                self.render_preview(*payload)

    @staticmethod
    def color_result(item):
        if item.text() in {"Passed", "Completed"}:
            item.setForeground(theme_color("success"))
        elif item.text() in {"Failed", "Skipped", "Aborted"}:
            item.setForeground(theme_color("failure"))

    def add_recent(self, action, result, detail, prompt="", preview="", expected=""):
        bar = self.recent_table.verticalScrollBar()
        follow_results = self.following_preview and bar.value() >= bar.maximum()
        row = self.recent_table.rowCount()
        self.recent_table.insertRow(row)
        for column, value in enumerate((action, result, detail)):
            item = QTableWidgetItem(value)
            item.setToolTip(value)
            if column == 0:
                item.setData(Qt.ItemDataRole.UserRole, (f"{action} · {result}", prompt, preview or detail, expected))
            if column == 1:
                self.color_result(item)
            self.recent_table.setItem(row, column, item)
        if follow_results:
            self.recent_table.scrollToBottom()

    def measurement(self, data):
        name = WORKLOAD_NAMES.get(data["workload"], data["workload"])
        result = data["status"].capitalize()
        if data.get("decode_tps") is not None:
            details = [f"{data['decode_tps']:.1f} tokens/s"]
            if data.get("output_tokens") is not None:
                details.append(f"{data['output_tokens']} tokens")
            if data.get("ttft_s") is not None:
                details.append(f"first token {data['ttft_s']:.2f} s")
        elif data.get("texts_per_s") is not None:
            details = [f"{data['texts_per_s']:.1f} texts/s", f"{data['texts']} texts", f"{data['dimensions']} dimensions"]
        else:
            details = [data.get("reason", "No throughput reported")]
        if data.get("latency_s") is not None:
            details.append(f"{data['latency_s']:.2f} s")
        if data.get("stop_reason") == "limit":
            details.append("output limit reached")
        detail = " · ".join(details)
        preview = data.get("preview") or ""
        if data.get("vector_preview"):
            vector = ", ".join(f"{value:.4f}" for value in data["vector_preview"])
            preview = f"{detail}\n\nFirst vector values\n[{vector}, …]"
        prompt = self.current_input
        self.publish_preview(name, prompt, preview or detail)
        self.add_recent(f"{name} · repeat {data['repeat']}", result, detail, prompt,
                        f"{detail}\n\n{preview}" if preview and preview != detail else detail)
        self.activity.appendPlainText(f"  {name} · {result} · {detail}")

    def run_event(self, data):
        event = data["event"]
        if event == "inventory_check":
            self.set_step("Rechecking the GGUF folder", "The CLI verifies that the selected files still exist.")
        elif event == "run_started":
            self.model_count = data["models"]
        elif event == "eta":
            self.eta = time.monotonic() + data["seconds"]
        elif event == "shortlist_selected":
            self.eta = None
            finalists = data["models"]
            detail = ", ".join(finalists) if finalists else "No model had a complete score in a screening category."
            self.set_step(f"Quick screening selected {len(finalists)} finalists", detail)
            self.activity.appendPlainText(self.live_phase.text() + " · " + detail)
            if finalists:
                self.model_count = len(finalists)
                self.progress.setRange(0, self.model_count)
                self.progress.setValue(0)
        elif event == "model_started":
            self.current_index = data["index"]
            stage = {"quick": "Quick", "full": "Finalist"}.get(data.get("stage"), "Model")
            self.live_model.setText(f"{stage} {self.current_index}/{self.model_count} · {data['model']}")
            self.activity.appendPlainText(self.live_model.text())
            self.set_step("Checking memory headroom")
        elif event == "model_fingerprinting":
            self.set_step("Reading the model fingerprint",
                          f"Reading {gib(data['size_bytes'])} on disk · Estimated RAM {gib(data['estimate_bytes'])}")
        elif event == "worker_loading":
            self.timeline.reset()
            detail = "Waiting for llama.cpp to load the model."
            if data.get("gpu_layers") is not None:
                detail = f"Requested {data['gpu_layers']} GPU layers."
            self.set_step(f"Loading worker {data['worker']} of {data['workers']}", detail)
        elif event == "worker_ready":
            detail = f"{data['load_s']:.2f} s · {data['placement'].upper()}"
            if data.get("gpu_layers") is not None:
                detail += f" · {data['gpu_layers']}/{data['total_layers']} layers on {data['gpu_device']}"
            self.add_recent("Model loaded", "Completed", detail)
            self.activity.appendPlainText(f"  Loaded {detail}")
        elif event == "repeat_started":
            self.repeat_detail = f"Repeat {data['repeat']}/{data['repeats']} · {REPEAT_NAMES.get(data['phase'], data['phase'])}"
        elif event == "workload_started":
            name = WORKLOAD_NAMES.get(data["workload"], data["workload"])
            detail = self.repeat_detail
            if data["task"] == "embedding":
                detail += f" · {data['inputs']} input texts"
            self.set_step(name, detail)
            self.current_action, self.current_input = name, data["prompt"]
            self.receiving_output = False
            placeholders = {"generation": "Waiting for generated text…", "embedding": "Waiting for the embedding result…",
                            "decision": "Waiting for a decision…"}
            self.preview_text.setPlaceholderText(placeholders[data["task"]])
            self.update_preview(name, self.current_input, "")
        elif event == "output_preview":
            if not self.receiving_output:
                self.live_detail.setText(self.live_detail.text() + " · Receiving output")
                self.receiving_output = True
            self.update_preview(self.current_action, self.current_input, data["text"])
        elif event == "measurement":
            self.measurement(data)
        elif event == "quality_started":
            if data["task"] == "generation":
                stage = {"quick": "Running Quick screening", "full": "Finishing the full suite"}.get(
                    data.get("stage"), "Checking answer quality")
                hint = "Reusing Quick results and answering the remaining questions" if data.get("stage") == "full" else (
                    "Zero-shot, then few-shot for each question" if self.paired_quality.isChecked() else "Zero-shot prompts")
                self.set_step(stage, hint)
            elif data["task"] == "decision":
                self.set_step("Scoring image decisions" if self.quality.currentData() == "image" else "Scoring decision quality",
                              "Comparing each selected option with its labeled answer.")
            else:
                title = "Scoring Persian retrieval" if data.get("language") == "fa" else "Scoring retrieval quality"
                self.set_step(title, "Embedding sample documents and ranking them for each query.")
        elif event == "quality_case_started":
            category = CASE_NAMES.get(data["category"], data["category"])
            variant = data.get("profile", "")
            profile = {"image-decision": "Image decision", "decision": "Decision"}.get(
                variant, "Few-shot" if variant.startswith("few-shot") else "Zero-shot")
            if data.get("language") == "fa":
                profile = "Persian " + profile.lower()
            self.current_action = f"Question {data['index']}/{data['total']} · {profile} · {category}"
            if data.get("retry"):
                self.current_action += " · Diagnostic retry"
            self.current_input = data["prompt"]
            self.receiving_output = False
            self.preview_text.setPlaceholderText("Waiting for the model’s answer…")
            detail = f"Answer limit: {data['token_limit']} tokens" if "token_limit" in data else ""
            if "attempt" in data:
                detail = f"Attempt {data['attempt']}/{data['attempts']} · " + detail
            self.set_step(self.current_action, detail)
            self.update_preview(self.current_action, self.current_input, "")
        elif event == "retry_result":
            result = "Passed" if data.get("passed") else "Failed" if data["executed"] else "Skipped"
            detail = data.get("reason") or "Original score retained"
            self.publish_preview(self.current_action, self.current_input, data.get("preview") or detail)
            self.add_recent(self.current_action, result, detail, self.current_input, data.get("preview") or detail)
        elif event == "quality_progress":
            result = "Passed" if data["case_passed"] else "Failed" if data["executed"] else "Skipped"
            if data.get("skip_kind") == "request":
                result = "Request error"
            detail = f"{data['passed']} passed of {data.get('scored', data['cases'])} scored"
            if data.get("reason"):
                detail += f" · {data['reason']}"
            output = data.get("preview") or ""
            reference = data.get("reference")
            criteria = data["category"] in {"instructions", "programming-writing", "programming-repair"}
            heading = "Grading criteria" if criteria else "Expected answer"
            expected = f"{heading} · {reference}" if reference else ""
            self.publish_preview(f"{self.current_action} · {result}", self.current_input, output or detail, expected)
            self.add_recent(self.current_action, result, detail, self.current_input,
                            f"{detail}\n\n{output}" if output else detail, expected)
        elif event == "retrieval_result":
            detail = f"Recall@3 {data['recall_at_3']:.0%} · Mean reciprocal rank {data['mrr']:.2f} · {data['cases']} queries"
            name = "Persian retrieval" if data.get("language") == "fa" else "Retrieval quality"
            self.add_recent(name, "Completed", detail)
            self.publish_preview(name, "", detail)
        elif event == "worker_unloading":
            self.set_step("Unloading the model", "Releasing the worker and saving measurements.")
        elif event == "telemetry":
            self.timeline.add_sample(data)
            if "vram_used_bytes" in data:
                percent = data.get("gpu_percent")
                usage = f"{percent}% · " if percent is not None else ""
                self.last_gpu_reading = f" · GPU {usage}{gib(data['vram_used_bytes'])} used"
            cpu = data.get("system_cpu_percent")
            cpu_text = "—" if cpu is None else f"{cpu:.1f}%"
            self.live_metrics.setText(f"CPU utilization {cpu_text}   ·   Available RAM {gib(data.get('ram_available_bytes'))}"
                                      f"   ·   Worker RSS {gib(data.get('rss_bytes'))}" + self.last_gpu_reading)
        elif event == "model_finished":
            result = data["status"].capitalize()
            if data["status"] != "aborted":
                self.progress.setValue(data["index"])
            if data.get("reason"):
                self.add_recent("Model outcome", result, data["reason"])
            self.activity.appendPlainText(f"  {result}" + (f" · {data['reason']}" if data.get("reason") else ""))
        if self.cancel_file and self.cancel_file.exists():
            self.live_phase.setText("Stopping the worker and saving completed measurements…")
            self.live_detail.clear()

    def stop_run(self):
        if self.running and self.cancel_file:
            try:
                self.cancel_file.touch(exist_ok=True)
            except OSError as exc:
                self.footer.setText(f"Could not request cancellation: {exc}")
                return
            self.stop.setEnabled(False)
            self.set_step("Stopping the worker", "Saving completed measurements before releasing the run.")

    def run_done(self, status, _, error):
        self.running = False
        self.snapshot.setEnabled(False)
        self.elapsed_timer.stop()
        self.follow_live.setEnabled(not self.following_preview)
        self.update_elapsed()
        self.stop.setEnabled(False)
        if self.cancel_file:
            try:
                self.cancel_file.unlink(missing_ok=True)
            except OSError:
                pass
            self.cancel_file = None
        title = {0: "Run complete", 130: "Run stopped", 1: "Run finished with incomplete or failed workloads"}.get(status, "Run could not start")
        self.set_step(title)
        if error:
            self.activity.appendPlainText(error)
        data = self.run_dir / "run.json"
        if status != 2 and data.is_file() and self.add_run_paths([data]):
            self.result_status.setText(f"{title} · Building the offline report…")
            self.generate_report([data], self.run_dir / "report.html")
            if status != 0 and not self.closing:
                self.footer.setText(f"{title} · Partial data saved in {self.run_dir}")
        else:
            self.footer.setText(error or title)
            if self.closing:
                self.close()
        self.update_controls()

    def save_result_preferences(self):
        if not self.result_preferences_loaded:
            return
        folder = self.output_path.text().strip()
        if folder:
            try:
                self.preferences.setValue("output_folder", str(Path(folder).expanduser().resolve()))
            except (OSError, RuntimeError):
                pass
        self.preferences.setValue("run_files", [str(path) for path in self.reports])
        if self.latest_report:
            self.preferences.setValue("latest_report", str(self.latest_report))

    def restore_results(self):
        previous = self.preferences.value("run_files", [], type=list)
        self.add_run_paths((path for path in previous if Path(path).is_file()), select=False)
        last = self.preferences.value("latest_report", "", type=str)
        if last and Path(last).is_file():
            self.latest_report = Path(last)
        self.result_preferences_loaded = True
        self.refresh_saved_folder()

    def refresh_saved_folder(self):
        folder = self.output_path.text().strip()
        if not folder:
            return
        try:
            root = Path(folder).expanduser()
            paths = [*root.glob("*/run.json"), *root.glob("*/rescored-run.json")]
        except (OSError, RuntimeError) as exc:
            self.result_status.setText(f"Could not read the run output folder: {exc}")
            return
        paths.extend(path for name in ("run.json", "rescored-run.json") if (path := root / name).is_file())
        paths.sort(key=self.modified_time, reverse=True)
        self.add_run_paths(paths, select=False)
        reports = [report for path in paths if (report := self.find_case_report(path))]
        reports.extend(report for report in root.glob("*.html") if self.has_case_history(report))
        if self.latest_report and self.latest_report.is_file():
            reports.append(self.latest_report)
        self.latest_report = max(reports, key=self.modified_time, default=None)
        if self.reports and not self.result_table.selectionModel().selectedRows():
            self.result_table.selectRow(0)
        self.save_result_preferences()
        self.update_controls()

    def browse_results(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Open benchmark run data", self.output_path.text(), "Run data (*.json)")
        if paths:
            self.add_run_paths(paths)

    def add_run_paths(self, paths, *, select=True):
        added = []
        errors = []
        for value in paths:
            path = Path(value).resolve()
            if path in self.reports:
                added.append(path)
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or data.get("schema") != 1 or not isinstance(data.get("models"), list):
                    raise ValueError("Unsupported run file")
                statuses = [model["status"] for model in data["models"]]
                settings = data.get("settings", {})
                config = f"{settings.get('mode', 'unknown').upper()} · {settings.get('context', '—')} ctx"
                if settings.get("quality_scope") in IMAGE_SCOPES:
                    config += " · " + ("Text + image decisions" if settings["quality_scope"] == "both" else "Image decisions")
                elif settings.get("quality") and any(model["metadata"].get("task") == "generation" for model in data["models"]):
                    profile = settings.get("quality_profile", "few-shot-v1" if settings.get("few_shot") else "zero-shot")
                    config += " · " + ("Paired quality" if profile == "paired" else
                                       "Few-shot" if profile.startswith("few-shot") else "Zero-shot")
                if settings.get("quality_scope") == "quick" and settings.get("quality"):
                    config += " · Quick"
                elif settings.get("quality_scope") == "shortlist":
                    config += " · Quick → Full"
                if settings.get("include_persian"):
                    config += " · Persian included"
                if data.get("rescore"):
                    config += " · Rescored"
                config += " · " + ("Speed off" if settings.get("speed") is False else "Speed on")
            except (OSError, ValueError, UnicodeError, KeyError, TypeError) as exc:
                errors.append(f"{path.name}: {exc}")
                continue
            row = self.result_table.rowCount()
            self.result_table.insertRow(row)
            descriptor = QTableWidgetItem(f"{path.parent.name} · {path.name}")
            descriptor.setToolTip(str(path))
            self.result_table.setItem(row, 0, descriptor)
            self.result_table.setItem(row, 1, QTableWidgetItem(config))
            self.result_table.setItem(row, 2, QTableWidgetItem(str(len(statuses))))
            counts = " · ".join(f"{statuses.count(item)} {item}" for item in dict.fromkeys(statuses))
            self.result_table.setItem(row, 3, QTableWidgetItem(counts or "No model measurements"))
            self.reports.append(path)
            added.append(path)
        if added and select:
            self.result_table.clearSelection()
            for path in added:
                index = self.result_table.model().index(self.reports.index(path), 0)
                self.result_table.selectionModel().select(
                    index, QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
                )
        self.result_status.setText("\n".join(errors) if errors else f"{len(self.reports)} saved run files available.")
        if added and select:
            self.save_result_preferences()
        self.update_controls()
        return bool(added)

    @staticmethod
    def modified_time(path):
        try:
            return path.stat().st_mtime
        except OSError:
            return 0

    @staticmethod
    def has_case_history(report):
        return Desktop.report_has_marker(report, 'id="evidence"')

    @staticmethod
    def is_current_report(report):
        return Desktop.report_has_marker(report, 'name="llmbench-report-layout" content="15"')

    @staticmethod
    def report_has_marker(report, marker):
        try:
            with report.open(encoding="utf-8") as stream:
                return marker in stream.read(16384)
        except (OSError, UnicodeError):
            return False

    def restored_report_path(self, path):
        name = "restored-report.html" if path.name == "run.json" else f"{path.stem}-restored.html"
        return path.with_name(name)

    def find_case_report(self, path):
        candidates = [self.restored_report_path(path)]
        if path.name == "run.json":
            candidates += [path.with_name("reviewed-report.html"), path.with_name("report.html")]
        elif path.name == "rescored-run.json":
            candidates.append(path.with_name("rescored-report.html"))
        return next((report for report in candidates if self.is_current_report(report)), None)

    def open_selected_result(self):
        rows = self.result_table.selectionModel().selectedRows()
        if len(rows) != 1 or self.reporting or self.running:
            return
        path = self.reports[rows[0].row()]
        report = self.find_case_report(path)
        if report:
            self.launch_report(report)
            return
        self.result_status.setText("Rebuilding the report from saved measurements…")
        self.generate_report([path], self.restored_report_path(path), open_when_ready=True)

    def choose_report_target(self):
        rows = self.result_table.selectionModel().selectedRows()
        if not rows:
            return
        paths = [self.reports[index.row()] for index in rows]
        target, _ = QFileDialog.getSaveFileName(
            self, "Save offline benchmark report", str(paths[0].parent / "combined-report.html"),
            "HTML report (*.html)"
        )
        if target:
            filename = Path(target)
            self.generate_report(paths, filename if filename.suffix else filename.with_suffix(".html"))

    def generate_report(self, paths, output, *, open_when_ready=False):
        self.reporting = True
        self.update_controls()
        command = Command(self, ["report", *[str(path) for path in paths], "--out", str(output)])
        command.done.connect(lambda status, _, error: self.report_done(output, status, error, open_when_ready))
        command.start()

    def report_done(self, output, status, error, open_when_ready=False):
        self.reporting = False
        if not status and output.is_file():
            self.latest_report = output
            self.save_result_preferences()
            self.result_status.setText(f"Report ready · {output}")
            self.footer.setText(f"Offline report saved in {output.parent}")
            if not self.closing:
                self.goto(3)
                if open_when_ready:
                    self.open_report()
        else:
            self.result_status.setText(error or "The offline report could not be generated.")
            self.footer.setText(self.result_status.text())
        self.update_controls()
        if self.closing:
            self.close()

    def open_report(self):
        self.launch_report(self.latest_report)

    def launch_report(self, report):
        if not report or not report.is_file():
            self.result_status.setText("The report file is unavailable. Rebuild it from the saved run data.")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(report))):
            self.result_status.setText(f"Could not open the browser. The report is saved at {report}.")

    def closeEvent(self, event):
        if self.running or self.reporting:
            self.closing = True
            if self.running:
                self.stop_run()
            event.ignore()
        else:
            self.save_result_preferences()
            for job in (self.scan_job, self.hardware_job):
                if job is not None:
                    job.process.kill()
                    job.process.waitForFinished(1000)
            event.accept()


def configure_appearance(app, theme="dark"):
    app.setProperty("theme", theme)
    if app.style().objectName() != "fusion":
        app.setStyle("Fusion")
    dark = theme == "dark"
    palette = QPalette()
    for role, light_color, dark_color in (
        (QPalette.ColorRole.Window, "#f3f5fa", "#121925"),
        (QPalette.ColorRole.WindowText, "#1c283b", "#e7edf7"),
        (QPalette.ColorRole.Base, "#ffffff", "#161f2e"),
        (QPalette.ColorRole.AlternateBase, "#f8faff", "#1a2536"),
        (QPalette.ColorRole.Text, "#1c283b", "#e7edf7"),
        (QPalette.ColorRole.Button, "#f6f8fc", "#233149"),
        (QPalette.ColorRole.ButtonText, "#243650", "#e7edf7"),
        (QPalette.ColorRole.Highlight, "#245eca", "#3973cc"),
        (QPalette.ColorRole.HighlightedText, "#ffffff", "#ffffff"),
        (QPalette.ColorRole.PlaceholderText, "#60728b", "#9dacc2"),
    ):
        palette.setColor(role, QColor(dark_color if dark else light_color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, theme_color("blocked_text"))
    app.setPalette(palette)
    app.setFont(QFont("Segoe UI" if sys.platform == "win32" else "Noto Sans", 10))
    assets = files("llmbench")
    style = assets.joinpath("desktop.qss").read_text(encoding="utf-8")
    if dark:
        style += assets.joinpath("desktop_dark.qss").read_text(encoding="utf-8")
    app.setStyleSheet(style)


def launch(models=None, output=None):
    app = QApplication([])
    app.setApplicationName("Offline LLM Benchmark")
    configure_appearance(app, QSettings("LLMBench", "Desktop").value("theme", "dark", type=str))
    window = Desktop(models, output)
    window.show()
    return app.exec()
