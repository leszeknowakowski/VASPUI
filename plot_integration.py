"""Live, spin-resolved integration of curves in an energy-bounded plot."""

import numpy as np
from pyqtgraph.Qt import QtCore, QtWidgets


def tag_curve(item, label, channel, display_sign=1):
    """Record physical channel identity independently of curve colour or sign."""
    item.integration_label = label
    item.integration_channel = channel
    item.integration_sign = display_sign
    return item


def integrate_curve(energies, values, limits):
    """Integrate linear segments, clipping at exact bounds without bridging NaNs."""
    energies, values = np.asarray(energies, float), np.asarray(values, float)
    if energies.ndim != 1 or values.shape != energies.shape:
        return float("nan")
    order = np.argsort(energies, kind="stable")
    energies, values = energies[order], values[order]
    low, high = sorted(limits)
    e0, e1, v0, v1 = energies[:-1], energies[1:], values[:-1], values[1:]
    left, right = np.maximum(e0, low), np.minimum(e1, high)
    valid = (right > left) & np.isfinite(e0) & np.isfinite(e1) & np.isfinite(v0) & np.isfinite(v1)
    e0, e1, v0, v1, left, right = (a[valid] for a in (e0, e1, v0, v1, left, right))
    slope = (v1 - v0) / (e1 - e0)
    return float(np.sum((right - left) * (v0 + slope * ((left + right) / 2 - e0))))


class PlotIntegration(QtCore.QObject):
    def __init__(self, plot, parent, title, units):
        super().__init__(parent)
        self.plot = plot
        self.title = title
        self.units = units
        self.dialog = None
        self.rows = []
        self._watched = set()
        self._signature = None
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh)
        self.button = QtWidgets.QPushButton("Integrate", parent)
        self.button.setToolTip("Show live integrals of visible curves over the bounded energy range")
        self.button.clicked.connect(self.show)
        plot.sigRangeChanged.connect(self.schedule_refresh)
        plot.scene().changed.connect(self.schedule_refresh)

    def show(self):
        if self.dialog is None:
            self.dialog = QtWidgets.QDialog(self.parent())
            self.dialog.setWindowTitle(self.title)
            self.dialog.resize(850, 420)
            self.dialog.setStyleSheet(
                "QDialog { background: #f5f5f5; color: #202020; }"
                "QLabel { color: #202020; background: transparent; }"
                "QTableWidget { background: white; color: #202020; gridline-color: #d0d0d0; }"
                "QHeaderView::section { color: #202020; }"
            )
            layout = QtWidgets.QVBoxLayout(self.dialog)
            self.range_label = QtWidgets.QLabel()
            layout.addWidget(self.range_label)
            self.table = QtWidgets.QTableWidget(0, 3)
            self.table.setHorizontalHeaderLabels([
                "Plot", f"α / spin up ({self.units})", f"β / spin down ({self.units})"
            ])
            self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
            self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
            self.table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
            layout.addWidget(self.table)
            note = QtWidgets.QLabel("Integrals use the bounded energy interval; each visible curve is listed separately.")
            note.setWordWrap(True)
            layout.addWidget(note)
        self.dialog.show()
        self.refresh()
        self.dialog.raise_()
        self.dialog.activateWindow()

    def schedule_refresh(self, *_args):
        if self.dialog is not None and self.dialog.isVisible() and not self.timer.isActive():
            self.timer.start(0)

    def refresh(self):
        if self.dialog is None or not self.dialog.isVisible():
            return
        limits = tuple(sorted(self.plot.viewRange()[1]))
        rows, counts = {}, {}
        curves = self.plot.listDataItems()
        current = set(curves)
        for item in self._watched - current:
            try:
                item.sigPlotChanged.disconnect(self.schedule_refresh)
                item.visibleChanged.disconnect(self.schedule_refresh)
            except (RuntimeError, TypeError):
                pass
        for item in current - self._watched:
            item.sigPlotChanged.connect(self.schedule_refresh)
            item.visibleChanged.connect(self.schedule_refresh)
        self._watched = current
        for item in curves:
            channel = getattr(item, "integration_channel", None)
            if channel is None:
                continue  # Exclude reference lines and other annotations.
            label = item.integration_label
            count_key = (label, channel)
            occurrence = counts.get(count_key, 0)
            counts[count_key] = occurrence + 1
            if not item.isVisible():
                continue
            values, energies = item.xData, item.yData
            if values is None or energies is None:
                continue
            key = (label, occurrence)
            row = rows.setdefault(key, {"label": label, "alpha": None, "beta": None})
            row[channel] = item.integration_sign * integrate_curve(energies, values, limits)
        self.rows = list(rows.values())
        contents = [tuple(row[k] for k in ("label", "alpha", "beta")) for row in self.rows]
        signature = (limits, repr(contents))
        if signature == self._signature:
            return
        self._signature = signature
        self.range_label.setText(f"Energy range: {limits[0]:.6g} to {limits[1]:.6g} eV")
        self.table.setRowCount(len(contents))
        for row_index, row in enumerate(contents):
            for column, value in enumerate(row):
                text = value if column == 0 else ("—" if value is None or not np.isfinite(value) else f"{value:.8g}")
                self.table.setItem(row_index, column, QtWidgets.QTableWidgetItem(text))
