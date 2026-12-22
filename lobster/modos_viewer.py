"""Single-directory, spin-resolved MO DOS graphs above saved MO pictures."""

import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from lobster.flow_chart import _FlowChartPanel
from lobster.mo_diagram import FlowChartFrame, LobsterModel


def load_lcfo_doscar(path):
    from lobster.lobster_outputs import Doscar

    return Doscar(str(path), is_lcfo=True, structure_file=None)


@dataclass(frozen=True)
class MODOSOrbital:
    frame: FlowChartFrame
    image_path: Path | None


class MODOSDataset:
    def __init__(self, directory, doscar_loader=None):
        self.directory = Path(directory)
        if not self.directory.is_dir():
            raise FileNotFoundError(f"Directory not found: {directory}")
        self.lcfo_path = LobsterModel.default_lcfo_path(str(self.directory / "MO_Diagram.lobster"))
        if not Path(self.lcfo_path).is_file():
            raise FileNotFoundError(f"LCFO DOSCAR not found: {self.lcfo_path}")
        loader = doscar_loader or load_lcfo_doscar
        self.doscar = loader(self.lcfo_path)
        self.orbitals = []
        self.errors = []
        paths = sorted(path for path in self.directory.iterdir()
                       if path.is_file() and path.name.lower().endswith("mo_diagram.lobster"))
        if paths:
            for path in paths:
                diagram = LobsterModel.load(str(path))
                for spin in ("alpha", "beta"):
                    data = LobsterModel._select_spin_data(diagram, spin)
                    for index, label in enumerate(data.molecular_orbitals):
                        self._add_orbital(path, label, spin, index, LobsterModel._mo_energy(data, index))
        else:
            # Saved pictures and LCFO DOS are sufficient even without MO diagrams.
            labels = list(dict.fromkeys(key for pdos in self.doscar.pdos for key in pdos))
            for spin in ("alpha", "beta"):
                for index, label in enumerate(labels):
                    self._add_orbital(self.directory / "MO_Diagram.lobster", label, spin, index, float("nan"))

        image_counts = Counter(orbital.image_path for orbital in self.orbitals if orbital.image_path is not None)
        self.orbitals = [MODOSOrbital(orbital.frame, orbital.image_path if image_counts[orbital.image_path] == 1 else None)
                         for orbital in self.orbitals]
        if not self.orbitals:
            raise ValueError("No MO DOS traces found in the LCFO DOSCAR.")
        if not any(orbital.image_path is not None for orbital in self.orbitals):
            raise FileNotFoundError("No matching saved MO JPEG pictures found. Use MO Diagram to render and save pictures first.")

    def _add_orbital(self, path, label, spin, index, energy):
        result = LobsterModel._lcfo_dos_for_molecular_orbital(self.doscar, label, spin)
        if result is None:
            self.errors.append(f"No DOS for {label} ({spin})")
            return
        dos_label, entities, energies, values = result
        frame = FlowChartFrame(
            file_index=0, path=str(path), lcfo_path=self.lcfo_path, spin=spin,
            mo_index=index, mo_label=str(label), mo_energy=energy, contributions=(),
            dos_orbital_label=dos_label, entity_labels=entities, energies=energies,
            dos_values=values, intervals=(),
        )
        image = _FlowChartPanel.find_matching_file(frame, (".jpg", ".jpeg"))
        if image is not None and not QtGui.QImageReader(str(image)).canRead():
            image = None
        self.orbitals.append(MODOSOrbital(frame, image))


class _MODOSPanel(_FlowChartPanel):
    def __init__(self, orbital):
        self.saved_image_path = orbital.image_path
        super().__init__(orbital.frame.path, [orbital.frame], coefficient_threshold=0)
        frame = orbital.frame
        spin_label = "Spin up (α)" if frame.spin == "alpha" else "Spin down (β)"
        energy_label = f" · MO energy {frame.mo_energy:.3f} eV" if np.isfinite(frame.mo_energy) else ""
        self.title.setText(f"{frame.mo_label}\n{spin_label}{energy_label}")
        self.mo_combo.hide()
        self.plot.setLabel("bottom", "MODOS", units="states/eV")
        self.plot.setMinimumHeight(260)
        self.setFixedWidth(270)

    def find_mo_image(self, frame):
        return self.saved_image_path

    def update_mo_image(self):
        super().update_mo_image()
        if self.current_mo_pixmap is None:
            self.mo_image_label.setText("No matching saved JPEG for this MO/spin")
            self.mo_image_label.setWordWrap(True)
            self.mo_image_label.setToolTip("Save the missing MO picture from MO Diagram, then reload this directory.")
            self.mo_image_label.setCursor(QtCore.Qt.ArrowCursor)
            self.mo_image_label.show()


class MODOSViewer(QtWidgets.QMainWindow):
    def __init__(self, directory=None, parent=None, doscar_loader=None):
        super().__init__(parent)
        self.base_dir = str(directory or getattr(parent, "dir", None) or os.getcwd())
        self.doscar_loader = doscar_loader
        self.dataset = None
        self.panels = []
        self.setWindowTitle("LOBSTER MODOS Viewer")
        self.resize(1400, 850)
        container = QtWidgets.QWidget()
        self.setCentralWidget(container)
        layout = QtWidgets.QVBoxLayout(container)
        controls = QtWidgets.QHBoxLayout()
        layout.addLayout(controls)
        choose = QtWidgets.QPushButton("Choose Directory")
        choose.clicked.connect(self.choose_directory)
        controls.addWidget(choose)
        reload_button = QtWidgets.QPushButton("Reload")
        reload_button.clicked.connect(lambda: self.load_directory(self.base_dir))
        controls.addWidget(reload_button)
        controls.addWidget(QtWidgets.QLabel("Spin"))
        self.spin_combo = QtWidgets.QComboBox()
        self.spin_combo.addItem("Spin up (alpha)", ("alpha",))
        self.spin_combo.addItem("Spin down (beta)", ("beta",))
        self.spin_combo.addItem("Both spins", ("alpha", "beta"))
        self.spin_combo.currentIndexChanged.connect(self.refresh_panels)
        controls.addWidget(self.spin_combo)
        controls.addStretch()
        self.directory_label = QtWidgets.QLabel()
        self.directory_label.setWordWrap(True)
        layout.addWidget(self.directory_label)
        self.status_label = QtWidgets.QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        layout.addWidget(self.scroll, 1)
        self.panel_widget = QtWidgets.QWidget()
        self.panel_layout = QtWidgets.QHBoxLayout(self.panel_widget)
        self.panel_layout.setContentsMargins(0, 0, 0, 0)
        self.panel_layout.setAlignment(QtCore.Qt.AlignLeft)
        self.scroll.setWidget(self.panel_widget)
        self.load_directory(self.base_dir)

    def choose_directory(self):
        directory = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose MODOS directory", self.base_dir)
        if directory:
            self.load_directory(directory)

    def load_directory(self, directory):
        self.base_dir = str(directory)
        self.directory_label.setText(self.base_dir)
        try:
            self.dataset = MODOSDataset(directory, self.doscar_loader)
        except Exception as error:
            self.dataset = None
            self.clear_panels()
            self.status_label.setText(f"Could not load MODOS: {error}")
            return False
        available = {orbital.frame.spin for orbital in self.dataset.orbitals}
        for index in range(self.spin_combo.count()):
            self.spin_combo.model().item(index).setEnabled(bool(set(self.spin_combo.itemData(index)) & available))
        if not set(self.spin_combo.currentData()) & available:
            self.spin_combo.setCurrentIndex(0 if "alpha" in available else 1)
        self.refresh_panels()
        return True

    def clear_panels(self):
        self.panels = []
        while self.panel_layout.count():
            widget = self.panel_layout.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()

    def refresh_panels(self, *_args):
        self.clear_panels()
        if self.dataset is None:
            return
        spins = self.spin_combo.currentData()
        orbitals = [orbital for orbital in self.dataset.orbitals if orbital.frame.spin in spins]
        for orbital in orbitals:
            panel = _MODOSPanel(orbital)
            self.panel_layout.addWidget(panel)
            if self.panels:
                panel.plot.setYLink(self.panels[0].plot)
            self.panels.append(panel)
        if self.panels:
            energies = self.dataset.doscar.energies
            self.panels[0].plot.setYRange(float(np.min(energies)), float(np.max(energies)), padding=0)
            x_min, x_max = 0.0, 0.0
            for orbital in orbitals:
                values = np.asarray(orbital.frame.dos_values, dtype=float)
                values = values[np.isfinite(values)]
                if orbital.frame.spin == "beta":
                    values = -values
                if values.size:
                    x_min = min(x_min, float(np.min(values)))
                    x_max = max(x_max, float(np.max(values)))
            if x_min == x_max:
                x_min = -1.0 if "beta" in spins else 0.0
                x_max = 1.0 if "alpha" in spins else 0.0
            for panel in self.panels:
                panel.plot.setXRange(x_min, x_max, padding=0.05)
        missing = sum(orbital.image_path is None for orbital in orbitals)
        message = f"{len(orbitals)} MO DOS graph(s) · saved pictures below each graph"
        if missing:
            message += f" · {missing} missing or ambiguous JPEG picture(s)"
        if self.dataset.errors:
            message += f" · {len(self.dataset.errors)} unavailable MO/spin trace(s)"
        self.status_label.setText(message)


def main():
    import sys
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    viewer = MODOSViewer(directory=sys.argv[1] if len(sys.argv) > 1 else None)
    viewer.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
