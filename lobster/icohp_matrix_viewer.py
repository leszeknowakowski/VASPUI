import sys
import re
import os
import json
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from vtk import vtkActor, vtkLineSource, vtkPolyDataMapper, vtkSphereSource
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
from pymatgen.electronic_structure.core import Spin
from pymatgen.io.lobster.outputs import Icohplist

try:
    from lobster.custom_color_bar import EditableColorBarItem
except ImportError:
    # Keep direct script execution working: python lobster/icohp_matrix_viewer.py
    from custom_color_bar import EditableColorBarItem


ACTION_CLASS = getattr(QtWidgets, "QAction", None) or QtGui.QAction

ICOHPLIST_FILENAME = (
    r"D:\syncme\modelowanie DFT\co3o4_new_new\9.deep_o2_reduction\GOOD"
    r"\1.spin_up\HSE\1.gas_to_metaloxo\5.o2_2minus\ICOHPLIST.lobster"
)
ICOHP_COLORMAP_NAME = "ICOHP Mathematica"
DEFAULT_COLORMAP = ICOHP_COLORMAP_NAME
LOCAL_ICOHPLIST_FILENAME = "ICOHPLIST.lobster"
PRESET_FORMAT = "vaspui.icohp-matrix-preset"
PRESET_VERSION = 1

# Mathematica RGBColor stops scaled to pyqtgraph's expected 8-bit RGBA values.
ICOHP_COLORMAP_STOPS = (
    (0.0, (75, 108, 174, 255)),
    (0.48, (105, 189, 170, 255)),
    (0.49, (223, 243, 160, 255)),
    (0.5, (255, 255, 255, 255)),
    (0.51, (253, 200, 120, 255)),
    (0.52, (230, 89, 73, 255)),
    (1.0, (81, 3, 34, 255)),
)


def make_icohp_colormap():
    positions = np.array(
        [position for position, _ in ICOHP_COLORMAP_STOPS],
        dtype=float,
    )
    colors = np.array(
        [color for _, color in ICOHP_COLORMAP_STOPS],
        dtype=np.ubyte,
    )
    return pg.ColorMap(positions, colors, name=ICOHP_COLORMAP_NAME)


class MatrixImageItem(pg.ImageItem):
    """Image item that shows the matrix value under the cursor as a tooltip."""

    def __init__(self, matrix, orbitals_1, orbitals_2, spin_label):
        super().__init__(matrix)
        self.matrix = matrix
        self.orbitals_1 = orbitals_1
        self.orbitals_2 = orbitals_2
        self.spin_label = spin_label
        self.double_click_callback = None
        self.setAcceptHoverEvents(True)

    def hoverEvent(self, event):
        if event.isExit():
            QtWidgets.QToolTip.hideText()
            return

        position = event.pos()
        x_index = int(position.x())
        y_index = int(position.y())

        if not self._has_value_at(x_index, y_index):
            QtWidgets.QToolTip.hideText()
            return

        tooltip = (
            f"{self.spin_label}\n"
            f"{self.orbitals_1[x_index]} - {self.orbitals_2[y_index]}\n"
            f"ICOHP: {self.matrix[x_index, y_index]:.4f}"
        )
        QtWidgets.QToolTip.showText(event.screenPos().toPoint(), tooltip)

    def mouseDoubleClickEvent(self, event):
        position = event.pos()
        x_index = int(position.x())
        y_index = int(position.y())

        if self._has_value_at(x_index, y_index):
            if self.double_click_callback is not None:
                self.double_click_callback(x_index, y_index)
            event.accept()
            return

        super().mouseDoubleClickEvent(event)

    def set_double_click_callback(self, callback):
        self.double_click_callback = callback

    def _has_value_at(self, x_index, y_index):
        return (
            0 <= x_index < self.matrix.shape[0]
            and 0 <= y_index < self.matrix.shape[1]
            and np.isfinite(self.matrix[x_index, y_index])
        )


class IcohpDataset:
    """Loads and exposes ICOHPLIST bond data."""

    def __init__(self, filename):
        self.filename = filename
        self.icohp_obj = self._load_icohplist()
        self.icohplist = self.icohp_obj.icohplist
        self.bond_keys = list(self.icohplist.keys())
        self.bond_metadata = self._load_bond_metadata()
        self.color_levels = self._calculate_color_levels()

        if not self.bond_keys:
            raise ValueError(f"No bonds found in ICOHPLIST file: {filename}")

    def _load_icohplist(self):
        return Icohplist(
            filename=self.filename,
            are_coops=False,
        )

    def _load_bond_metadata(self):
        collection = getattr(self.icohp_obj, "icohpcollection", None)
        if collection is None:
            return [
                {
                    "atom_pair": str(bond_key),
                    "atom1": None,
                    "atom2": None,
                    "translation": (0, 0, 0),
                    "total_icohp": {},
                }
                for bond_key in self.bond_keys
            ]

        atom1_list = getattr(collection, "_list_atom1", [])
        atom2_list = getattr(collection, "_list_atom2", [])
        translation_list = getattr(collection, "_list_translation", [])
        total_icohp_list = getattr(collection, "_list_icohp", [])

        metadata = []

        for index, bond_key in enumerate(self.bond_keys):
            atom1 = self._get_list_value(atom1_list, index, str(bond_key))
            atom2 = self._get_list_value(atom2_list, index, "")
            translation = self._get_list_value(translation_list, index, (0, 0, 0))
            total_icohp = self._get_list_value(total_icohp_list, index, {})

            metadata.append(
                {
                    "atom_pair": self._format_atom_pair(atom1, atom2),
                    "atom1": atom1,
                    "atom2": atom2,
                    "translation": translation,
                    "total_icohp": total_icohp,
                }
            )

        return metadata

    @staticmethod
    def _get_list_value(values, index, fallback):
        if index >= len(values):
            return fallback

        return values[index]

    @staticmethod
    def _format_atom_pair(atom1, atom2):
        if atom2:
            return f"{atom1} - {atom2}"

        return str(atom1)

    def bond_count(self):
        return len(self.bond_keys)

    def get_bond(self, index):
        bond_key = self.bond_keys[index]
        return bond_key, self.icohplist[bond_key], self.bond_metadata[index]

    def _calculate_color_levels(self):
        values = []

        for bond_data in self.icohplist.values():
            for orbital_data in (bond_data.get("orbitals") or {}).values():
                icohp_by_spin = orbital_data.get("icohp", {})
                values.extend(float(value) for value in icohp_by_spin.values())

        if not values:
            return -1.0, 1.0

        minimum = min(values)
        maximum = max(values)
        biggest = max(abs(minimum), abs(maximum))
        minimum = - biggest
        maximum = biggest
        if minimum == maximum:
            return minimum - 1.0, maximum + 1.0

        return minimum, maximum


class OrbitalMatrixBuilder:
    """Builds orbital-resolved ICOHP matrices for a single bond."""

    @staticmethod
    def build(bond_data, spin):
        orbitals_dict = bond_data.get("orbitals") or {}

        orbitals_1 = []
        orbitals_2 = []
        orbital_1_indexes = {}
        orbital_2_indexes = {}

        for orbital_key in orbitals_dict:
            orbital_1, orbital_2 = OrbitalMatrixBuilder._split_orbital_key(
                orbital_key
            )
            OrbitalMatrixBuilder._add_orbital(
                orbital_1,
                orbitals_1,
                orbital_1_indexes,
            )
            OrbitalMatrixBuilder._add_orbital(
                orbital_2,
                orbitals_2,
                orbital_2_indexes,
            )

        matrix = np.zeros((len(orbitals_1), len(orbitals_2)))

        for orbital_key, orbital_data in orbitals_dict.items():
            orbital_1, orbital_2 = OrbitalMatrixBuilder._split_orbital_key(
                orbital_key
            )
            row = orbital_1_indexes[orbital_1]
            column = orbital_2_indexes[orbital_2]
            matrix[row, column] = orbital_data["icohp"].get(spin, 0.0)

        return matrix, orbitals_1, orbitals_2

    @staticmethod
    def combine(bonds, mode="SUM"):
        """Align orbital pairs and combine available values independently per spin."""
        if mode not in ("SUM", "AVERAGE"):
            raise ValueError(f"Unknown matrix combination: {mode}")
        left, right, entries = [], [], []
        for bond in bonds:
            for key, orbital in (bond.get("orbitals") or {}).items():
                orbital_1, orbital_2 = OrbitalMatrixBuilder._split_orbital_key(key)
                if orbital_1 not in left:
                    left.append(orbital_1)
                if orbital_2 not in right:
                    right.append(orbital_2)
                entries.append((orbital_1, orbital_2, orbital.get("icohp", {})))
        matrices = []
        for spin in (Spin.up, Spin.down):
            totals = np.zeros((len(left), len(right)))
            counts = np.zeros_like(totals, dtype=int)
            for orbital_1, orbital_2, values in entries:
                value = values.get(spin)
                if value is not None and np.isfinite(value):
                    row, column = left.index(orbital_1), right.index(orbital_2)
                    totals[row, column] += value
                    counts[row, column] += 1
            matrix = np.full_like(totals, np.nan)
            present = counts > 0
            matrix[present] = (totals[present] / counts[present]
                               if mode == "AVERAGE" else totals[present])
            matrices.append(matrix)
        return *matrices, left, right

    @staticmethod
    def _split_orbital_key(orbital_key):
        return orbital_key.split("-", maxsplit=1)

    @staticmethod
    def _add_orbital(orbital, orbitals, indexes):
        if orbital in indexes:
            return

        indexes[orbital] = len(orbitals)
        orbitals.append(orbital)


class SpinMatrixPlots:
    """Owns the pyqtgraph plots for spin-up and spin-down matrices."""

    def __init__(self, graphics):
        self.graphics = graphics
        self.show_values = False
        self.interaction_double_click_callback = None

        self.plot_up = self.graphics.addPlot(title="Spin Up", row=0, col=0)
        self.plot_down = self.graphics.addPlot(title="Spin Down", row=0, col=1)

        self.colorbar = EditableColorBarItem(
            colorMap=self._default_colormap(),
            width=30,
            orientation="vertical",
            interactive=True,
            label="Intensity",
            colorMapMenu=self._colormap_menu(),
        )

        self.graphics.addItem(self.colorbar, row=0, col=2)

    def set_interaction_double_click_callback(self, callback):
        self.interaction_double_click_callback = callback

    def update(self, matrix_up, matrix_down, orbitals_1, orbitals_2, levels=None):
        self.plot_up.clear()
        self.plot_down.clear()

        if levels is None:
            levels = self._symmetric_levels(matrix_up, matrix_down)
        colormap = self._current_colormap()

        image_up = self._add_matrix_image(
            self.plot_up,
            matrix_up,
            orbitals_1,
            orbitals_2,
            "Spin Up",
            colormap,
            levels,
        )
        image_down = self._add_matrix_image(
            self.plot_down,
            matrix_down,
            orbitals_1,
            orbitals_2,
            "Spin Down",
            colormap,
            levels,
        )

        self._connect_double_click(image_up, orbitals_1, orbitals_2)
        self._connect_double_click(image_down, orbitals_1, orbitals_2)

        self.colorbar.setImageItem([image_up, image_down])
        self.colorbar.setLevels(levels)

        self._configure_axes(orbitals_1, orbitals_2)

        if self.show_values:
            self._add_value_labels(self.plot_up, matrix_up, levels)
            self._add_value_labels(self.plot_down, matrix_down, levels)

        self.view_all()

    def set_show_values(self, show_values):
        self.show_values = show_values

    def show_empty(self, message="No ICOHPLIST data loaded"):
        self.plot_up.clear()
        self.plot_down.clear()

        for plot in (self.plot_up, self.plot_down):
            plot.getAxis("bottom").setTicks([])
            plot.getAxis("left").setTicks([])
            plot.setAspectLocked(False)

        self._add_empty_text(self.plot_up, message)
        self._add_empty_text(self.plot_down, message)
        self.colorbar.setImageItem([])
        self.colorbar.setLevels((-1.0, 1.0))

    def view_all(self):
        for plot in (self.plot_up, self.plot_down):
            plot.getViewBox().autoRange()

    @staticmethod
    def _add_empty_text(plot, message):
        text = pg.TextItem(message, anchor=(0.5, 0.5))
        plot.addItem(text)
        text.setPos(0.0, 0.0)
        plot.setRange(xRange=(-1.0, 1.0), yRange=(-1.0, 1.0), padding=0.0)

    @staticmethod
    def _add_matrix_image(
        plot,
        matrix,
        orbitals_1,
        orbitals_2,
        spin_label,
        colormap,
        levels,
    ):
        image = MatrixImageItem(matrix, orbitals_1, orbitals_2, spin_label)
        image.setColorMap(colormap)
        image.setLevels(levels)
        plot.addItem(image)
        return image

    def _connect_double_click(self, image, orbitals_1, orbitals_2):
        image.set_double_click_callback(
            lambda x_index, y_index: self._interaction_double_clicked(
                orbitals_1[x_index],
                orbitals_2[y_index],
            )
        )

    def _interaction_double_clicked(self, orbital_1, orbital_2):
        if self.interaction_double_click_callback is None:
            return

        self.interaction_double_click_callback(f"{orbital_1}-{orbital_2}")

    def _configure_axes(self, orbitals_1, orbitals_2):
        bottom_ticks = [(index + 0.5, orbital) for index, orbital in enumerate(orbitals_1)]
        left_ticks = [(index + 0.5, orbital) for index, orbital in enumerate(orbitals_2)]

        for plot in (self.plot_up, self.plot_down):
            plot.getAxis("bottom").setTicks([bottom_ticks])
            plot.getAxis("left").setTicks([left_ticks])
            plot.setAspectLocked(True)

    def _add_value_labels(self, plot, matrix, levels):
        max_abs_level = max(abs(levels[0]), abs(levels[1]), 1.0)

        for x_index in range(matrix.shape[0]):
            for y_index in range(matrix.shape[1]):
                value = float(matrix[x_index, y_index])
                if not np.isfinite(value):
                    continue
                text = pg.TextItem(
                    text=f"{value:.2f}",
                    color=self._label_color(value, max_abs_level),
                    anchor=(0.5, 0.5),
                )
                text.setFont(self._label_font())
                text.setZValue(10)
                plot.addItem(text)
                text.setPos(x_index + 0.5, y_index + 0.5)

    @staticmethod
    def _label_color(value, max_abs_level):
        if abs(value) / max_abs_level > 0.55:
            return "w"

        return "k"

    @staticmethod
    def _label_font():
        font = QtGui.QFont()
        font.setPointSize(8)
        return font

    @staticmethod
    def _symmetric_levels(matrix_up, matrix_down):
        vmax = max(
            SpinMatrixPlots._abs_max(matrix_up),
            SpinMatrixPlots._abs_max(matrix_down),
        )

        if vmax == 0.0:
            vmax = 1.0

        return -vmax, vmax

    @staticmethod
    def _abs_max(matrix):
        values = np.abs(matrix[np.isfinite(matrix)])
        return float(values.max()) if values.size else 0.0

    @staticmethod
    def _default_colormap():
        if DEFAULT_COLORMAP == ICOHP_COLORMAP_NAME:
            return make_icohp_colormap()

        if DEFAULT_COLORMAP in pg.colormap.listMaps():
            return DEFAULT_COLORMAP

        return "viridis"

    @staticmethod
    def _colormap_menu():
        return pg.ColorMapMenu(
            userList=[make_icohp_colormap()],
            showColorMapSubMenus=True,
        )

    def _current_colormap(self):
        if self.colorbar._colorMap is None:
            default_colormap = self._default_colormap()
            if isinstance(default_colormap, pg.ColorMap):
                self.colorbar.setColorMap(default_colormap)
            else:
                self.colorbar.setColorMap(pg.colormap.get(default_colormap))

        return self.colorbar._colorMap


class ColorHandleSwatch(QtWidgets.QFrame):
    sigDoubleClicked = QtCore.Signal(object)

    def __init__(self, handle, parent=None):
        super().__init__(parent)
        self.handle = handle
        self.setFixedSize(36, 18)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setToolTip("Double-click to edit color")
        self.set_color(handle.color)

    def set_color(self, color):
        self.setStyleSheet(
            "QFrame {"
            f"background-color: #{color.red():02x}{color.green():02x}{color.blue():02x};"
            "border: 1px solid #444;"
            "}"
        )

    def mouseDoubleClickEvent(self, event):
        self.sigDoubleClicked.emit(self.handle)
        event.accept()


class ColorHandlePositionsDialog(QtWidgets.QDialog):
    """Numeric editor for the color bar handle positions."""

    def __init__(self, colorbar, parent=None):
        super().__init__(parent)
        self.colorbar = colorbar
        self.spinboxes = []
        self._loading_positions = False
        self._applying_position = False
        self._applying_color = False

        self.setWindowTitle("Color handle positions")
        self.resize(360, 260)
        self._setup_ui()
        self._connect_colorbar_signal()
        self.refresh_from_colorbar()

    def _setup_ui(self):
        layout = QtWidgets.QVBoxLayout(self)

        self.positions_layout = QtWidgets.QGridLayout()
        self.positions_layout.setColumnStretch(2, 1)
        layout.addLayout(self.positions_layout)

        close_button_type = self._dialog_button_type("Close")
        button_box = QtWidgets.QDialogButtonBox(close_button_type)
        close_button = button_box.button(close_button_type)
        if close_button is not None:
            close_button.clicked.connect(self.close)
        else:
            button_box.rejected.connect(self.close)
        layout.addWidget(button_box)

    def _connect_colorbar_signal(self):
        signal = getattr(self.colorbar, "sigColorHandlesChanged", None)
        if signal is not None:
            signal.connect(self.refresh_from_colorbar)

    def refresh_from_colorbar(self):
        if self._applying_position or self._applying_color:
            return

        self._loading_positions = True
        self._clear_position_widgets()

        handles = self._sorted_handles()
        if not handles:
            self.positions_layout.addWidget(
                QtWidgets.QLabel("No color handles"),
                0,
                0,
                1,
                3,
            )
            self._loading_positions = False
            return

        for column, label in enumerate(("Handle", "Color", "Position")):
            self.positions_layout.addWidget(QtWidgets.QLabel(label), 0, column)

        for row, handle in enumerate(handles, start=1):
            self.positions_layout.addWidget(QtWidgets.QLabel(str(row)), row, 0)
            self.positions_layout.addWidget(self._create_color_swatch(handle), row, 1)

            position_input = self._create_position_input(handle.color_pos)
            position_input.valueChanged.connect(
                lambda value, handle=handle: self._handle_position_changed(
                    handle,
                    value,
                )
            )
            self.positions_layout.addWidget(position_input, row, 2)
            self.spinboxes.append(position_input)

        self._loading_positions = False

    def _clear_position_widgets(self):
        self.spinboxes = []
        while self.positions_layout.count():
            item = self.positions_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _sorted_handles(self):
        return sorted(
            getattr(self.colorbar, "color_handles", []),
            key=lambda handle: handle.color_pos,
        )

    def _create_color_swatch(self, handle):
        swatch = ColorHandleSwatch(handle)
        swatch.sigDoubleClicked.connect(self._edit_handle_color)
        return swatch

    def _edit_handle_color(self, handle):
        color = QtWidgets.QColorDialog.getColor(handle.color, self)
        if not color.isValid():
            return

        self._applying_color = True
        try:
            handle.color = color
            handle.update()
            handle.sigColorChanged.emit()
        finally:
            self._applying_color = False

        self.refresh_from_colorbar()

    @staticmethod
    def _create_position_input(value):
        position_input = QtWidgets.QDoubleSpinBox()
        position_input.setRange(0.0, 1.0)
        position_input.setDecimals(4)
        position_input.setSingleStep(0.01)
        position_input.setKeyboardTracking(False)
        position_input.setAccelerated(True)
        position_input.setValue(float(value))
        return position_input

    def _handle_position_changed(self, handle, value):
        if self._loading_positions:
            return

        self._applying_position = True
        try:
            self._set_handle_position(handle, value)
        finally:
            self._applying_position = False

    def _set_handle_position(self, handle, value):
        setter = getattr(self.colorbar, "setColorHandlePosition", None)
        if setter is not None:
            setter(handle, value)
            return

        handle.color_pos = float(np.clip(value, 0.0, 1.0))
        self.colorbar._setColorHandlePos(handle)
        self.colorbar._colorHandleChanged()

    @staticmethod
    def _dialog_button_type(name):
        button_box = QtWidgets.QDialogButtonBox
        button_type = getattr(button_box, name, None)
        if button_type is not None:
            return button_type

        return getattr(button_box.StandardButton, name)


class IcohpMatrixViewer(QtWidgets.QWidget):
    """Main window for browsing orbital-resolved ICOHP matrices."""

    def __init__(
        self,
        dataset=None,
        load_error=None,
        parent=None,
        default_dir=None,
        levels=None,
        main_window=None,
        show_structure="auto",
    ):
        super().__init__(parent)
        owner = main_window or parent
        self.dataset = dataset
        self.load_error = load_error
        self.main_window = main_window or self._main_window_from_parent(parent)
        self.default_dir = Path(default_dir or getattr(owner, "dir", Path.cwd()))
        self.matrix_builder = OrbitalMatrixBuilder()
        self.current_bond_index = 0
        self.selected_bond_indices = []
        self.interaction_boxes = []
        self._interaction_dataset = None
        self._updating_interaction_selection = False
        self._selection_color_levels = None
        self.manual_color_levels = self._normalize_levels(levels)
        self.structure_highlight_actors = []
        self._structure_highlight_active = True
        self.show_structure = self._resolve_show_structure(show_structure)
        self.standalone_structure_viewer = None
        self.standalone_structure_control = None
        self.standalone_structure_container = None
        self.standalone_structure_layout = None
        self.plot_splitter = None
        self.plot_label_splitter = None
        self.shift_pressed = False
        self.color_handle_dialog = None

        self._setup_window()
        self._setup_menus()
        self._setup_controls()
        self._setup_graphics()
        self._setup_interaction_list()
        self._connect_signals()
        self._connect_structure_signals()
        self.cohpcar_plot_windows = []
        self._sync_level_inputs()
        self.update_plot()

    def showEvent(self, event):
        super().showEvent(event)
        self._structure_highlight_active = True
        self.refresh_structure_highlight()
        QtCore.QTimer.singleShot(0, self.matrix_plots.view_all)

    def _setup_window(self):
        self.resize(1800, 900)
        self.setWindowTitle("Orbital-resolved ICOHP matrices")
        self.main_layout = QtWidgets.QVBoxLayout(self)

    def _setup_menus(self):
        self.menu_bar = QtWidgets.QMenuBar(self)
        self.menu_bar.setNativeMenuBar(False)
        self.main_layout.setMenuBar(self.menu_bar)

        file_menu = self.menu_bar.addMenu("File")
        self.open_file_action = ACTION_CLASS("Open...", self)
        self.open_file_action.setShortcut("Ctrl+O")
        file_menu.addAction(self.open_file_action)

        color_map_menu = self.menu_bar.addMenu("Color Map")
        self.color_handle_positions_action = ACTION_CLASS(
            "Handle positions...",
            self,
        )
        color_map_menu.addAction(self.color_handle_positions_action)

        preset_menu = self.menu_bar.addMenu("Presets")
        self.save_preset_action = ACTION_CLASS("Save preset...", self)
        self.restore_preset_action = ACTION_CLASS("Restore preset...", self)
        preset_menu.addAction(self.save_preset_action)
        preset_menu.addAction(self.restore_preset_action)

    def _setup_controls(self):
        controls_layout = QtWidgets.QHBoxLayout()
        self.main_layout.addLayout(controls_layout)

        self.show_values_button = QtWidgets.QPushButton("Show numbers: Off")
        self.show_values_button.setCheckable(True)
        controls_layout.addWidget(self.show_values_button)

        controls_layout.addWidget(QtWidgets.QLabel("Min level"))
        self.min_level_input = self._create_level_input()
        controls_layout.addWidget(self.min_level_input)

        controls_layout.addWidget(QtWidgets.QLabel("Max level"))
        self.max_level_input = self._create_level_input()
        controls_layout.addWidget(self.max_level_input)

        self.apply_levels_button = QtWidgets.QPushButton("Apply levels")
        controls_layout.addWidget(self.apply_levels_button)

        self.auto_levels_button = QtWidgets.QPushButton("Auto levels")
        controls_layout.addWidget(self.auto_levels_button)

        controls_layout.addStretch()

        self.previous_button = QtWidgets.QPushButton("Previous")
        controls_layout.addWidget(self.previous_button)

        self.next_button = QtWidgets.QPushButton("Next")
        controls_layout.addWidget(self.next_button)

        self.info_label = QtWidgets.QLabel()
        self.info_label.setWordWrap(True)
        self.info_label.setMinimumHeight(28)
        if self.main_window is not None:
            self.main_layout.addWidget(self.info_label)

    def _setup_graphics(self):
        self.graphics = pg.GraphicsLayoutWidget()

        if self.main_window is None and self.show_structure:
            self.plot_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
            self.plot_splitter.addWidget(self.graphics)

            self.standalone_structure_container = QtWidgets.QWidget()
            self.standalone_structure_layout = QtWidgets.QVBoxLayout(
                self.standalone_structure_container
            )
            self.standalone_structure_layout.setContentsMargins(0, 0, 0, 0)
            self.standalone_structure_layout.setSpacing(0)
            self.plot_splitter.addWidget(self.standalone_structure_container)
            self.plot_splitter.setStretchFactor(0, 2)
            self.plot_splitter.setStretchFactor(1, 1)
            self.standalone_structure_container.hide()
            plot_area = self.plot_splitter
        else:
            plot_area = self.graphics

        if self.main_window is None:
            self.plot_label_splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
            self.plot_label_splitter.addWidget(plot_area)
            self.plot_label_splitter.addWidget(self.info_label)
            self.plot_label_splitter.setStretchFactor(0, 1)
            self.plot_label_splitter.setStretchFactor(1, 0)
            self.plot_label_splitter.setSizes([820, 60])
            self.main_layout.insertWidget(1, self.plot_label_splitter)
            self.matrix_content_widget = self.plot_label_splitter
        else:
            self.main_layout.insertWidget(1, plot_area)
            self.matrix_content_widget = plot_area

        self.matrix_plots = SpinMatrixPlots(self.graphics)
        self._load_standalone_structure()

    def _setup_interaction_list(self):
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.addWidget(QtWidgets.QLabel("Interactions"))
        layout.addWidget(QtWidgets.QLabel("Check bonds to display their orbital matrices"))
        self.combination_combo = QtWidgets.QComboBox()
        self.combination_combo.addItems(["SUM", "AVERAGE"])
        self.combination_combo.setEnabled(False)
        self.combination_combo.setToolTip(
            "Combine checked bonds separately for each spin. Average each orbital pair "
            "over the bonds that contain it; missing values remain blank."
        )
        layout.addWidget(self.combination_combo)
        self.interaction_layout = QtWidgets.QVBoxLayout()
        self.interaction_layout.setAlignment(QtCore.Qt.AlignTop)
        contents = QtWidgets.QWidget()
        contents.setLayout(self.interaction_layout)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(contents)
        self.interaction_scroll = scroll
        layout.addWidget(scroll)
        panel.setMinimumWidth(250)
        self.interaction_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.main_layout.removeWidget(self.matrix_content_widget)
        self.interaction_splitter.addWidget(panel)
        self.interaction_splitter.addWidget(self.matrix_content_widget)
        self.interaction_splitter.setStretchFactor(0, 0)
        self.interaction_splitter.setStretchFactor(1, 1)
        self.interaction_splitter.setSizes([320, 1480])
        self.main_layout.insertWidget(1, self.interaction_splitter, 1)

    def _ensure_interaction_list(self):
        if self._interaction_dataset is not self.dataset:
            self._populate_interaction_list()

    def _populate_interaction_list(self, selected_indices=None):
        self._updating_interaction_selection = True
        while self.interaction_layout.count():
            widget = self.interaction_layout.takeAt(0).widget()
            if widget is not None:
                widget.deleteLater()
        self.interaction_boxes = []
        count = self.dataset.bond_count() if self.dataset is not None else 0
        self.current_bond_index = max(0, min(self.current_bond_index, count - 1))
        if selected_indices is None:
            selected_indices = [self.current_bond_index] if count else []
        self.selected_bond_indices = sorted({index for index in selected_indices if 0 <= index < count})
        if self.selected_bond_indices and self.current_bond_index not in self.selected_bond_indices:
            self.current_bond_index = self.selected_bond_indices[-1]
        for index in range(count):
            key, data, metadata = self.dataset.get_bond(index)
            length = data.get("length")
            label = f"Bond {key}: {metadata.get('atom_pair', key)}"
            if length is not None:
                label += f" ({length:.4f} Å)"
            translation = tuple(metadata.get("translation", (0, 0, 0)))
            if any(translation):
                label += f" [{', '.join(map(str, translation))}]"
            box = QtWidgets.QCheckBox(label)
            box.setToolTip(label)
            box.setChecked(index in self.selected_bond_indices)
            box.toggled.connect(
                lambda checked, index=index: self._interaction_selection_changed(index, checked)
            )
            self.interaction_layout.addWidget(box)
            self.interaction_boxes.append(box)
        self._interaction_dataset = self.dataset
        self.combination_combo.setEnabled(len(self.selected_bond_indices) > 1)
        self._updating_interaction_selection = False

    def _interaction_selection_changed(self, index, checked):
        if self._updating_interaction_selection:
            return
        selected = set(self.selected_bond_indices)
        if checked:
            selected.add(index)
            self.current_bond_index = index
        else:
            selected.discard(index)
            if index == self.current_bond_index and selected:
                self.current_bond_index = max(selected)
        self.selected_bond_indices = sorted(selected)
        self.combination_combo.setEnabled(len(selected) > 1)
        self.update_plot()

    def _connect_signals(self):
        self.open_file_action.triggered.connect(self.open_file)
        self.color_handle_positions_action.triggered.connect(
            self.show_color_handle_positions_dialog
        )
        self.save_preset_action.triggered.connect(self.save_preset)
        self.restore_preset_action.triggered.connect(self.restore_preset)
        self.show_values_button.toggled.connect(self.toggle_value_labels)
        self.apply_levels_button.clicked.connect(self.apply_color_levels)
        self.auto_levels_button.clicked.connect(self.reset_color_levels)
        self.previous_button.clicked.connect(self.previous_bond)
        self.next_button.clicked.connect(self.next_bond)
        self.combination_combo.currentIndexChanged.connect(lambda _index: self.update_plot())
        self.matrix_plots.set_interaction_double_click_callback(
            self.open_cohpcar_for_interaction
        )

    def _connect_structure_signals(self):
        if self.main_window is None:
            return

        slider = self._structure_geometry_slider()
        if slider is not None:
            slider.valueChanged.connect(lambda _value: self.refresh_structure_highlight())

    @staticmethod
    def _create_level_input():
        level_input = QtWidgets.QDoubleSpinBox()
        level_input.setRange(-1.0e9, 1.0e9)
        level_input.setDecimals(4)
        level_input.setSingleStep(0.1)
        level_input.setKeyboardTracking(False)
        return level_input

    def show_color_handle_positions_dialog(self):
        if self.color_handle_dialog is not None:
            self.color_handle_dialog.refresh_from_colorbar()
            self.color_handle_dialog.show()
            self.color_handle_dialog.raise_()
            self.color_handle_dialog.activateWindow()
            return

        self.color_handle_dialog = ColorHandlePositionsDialog(
            self.matrix_plots.colorbar,
            self,
        )
        delete_on_close = self._qt_attribute("WA_DeleteOnClose")
        if delete_on_close is not None:
            self.color_handle_dialog.setAttribute(delete_on_close, True)
        self.color_handle_dialog.destroyed.connect(
            self._color_handle_dialog_destroyed
        )
        self.color_handle_dialog.show()
        self.color_handle_dialog.raise_()
        self.color_handle_dialog.activateWindow()

    def _color_handle_dialog_destroyed(self, *_args):
        self.color_handle_dialog = None

    @staticmethod
    def _qt_attribute(name):
        attribute = getattr(QtCore.Qt, name, None)
        if attribute is not None:
            return attribute

        widget_attribute = getattr(QtCore.Qt, "WidgetAttribute", None)
        if widget_attribute is None:
            return None

        return getattr(widget_attribute, name, None)

    def toggle_value_labels(self, checked):
        self.show_values_button.setText(
            "Show numbers: On" if checked else "Show numbers: Off"
        )
        self.matrix_plots.set_show_values(checked)
        self.update_plot()

    def open_file(self):
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open ICOHPLIST file",
            str(self.default_dir),
            "ICOHPLIST files (ICOHPLIST.lobster *.lobster);;All files (*)",
        )

        if not filename:
            return

        self.load_file(filename)

    def load_file(self, filename):
        try:
            dataset = IcohpDataset(filename)
        except Exception as error:
            self.dataset = None
            self.load_error = f"Could not load {filename}: {error}"
            self.current_bond_index = 0
            if self.main_window is None:
                self._clear_standalone_structure()
            self.update_plot()
            QtWidgets.QMessageBox.warning(self, "Load failed", self.load_error)
            return

        self.dataset = dataset
        self.load_error = None
        self.current_bond_index = 0
        if self.main_window is None:
            self.default_dir = Path(filename).resolve().parent
            self._load_standalone_structure(self.default_dir)
        if self.manual_color_levels is None:
            self._sync_level_inputs()
        self.update_plot()

    def apply_color_levels(self):
        levels = (
            self.min_level_input.value(),
            self.max_level_input.value(),
        )

        try:
            self.manual_color_levels = self._normalize_levels(levels)
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self, "Invalid levels", str(error))
            return

        self.update_plot()

    def reset_color_levels(self):
        self.manual_color_levels = None
        self._sync_level_inputs()
        self.update_plot()

    def save_preset(self):
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save ICOHP matrix preset",
            str(self.default_dir / "icohp_matrix.vaspui"),
            "VASPUI presets (*.vaspui)",
        )
        if not filename:
            return
        if not filename.lower().endswith(".vaspui"):
            filename += ".vaspui"

        try:
            self.save_preset_file(filename)
        except (OSError, ValueError) as error:
            QtWidgets.QMessageBox.warning(self, "Save preset failed", str(error))

    def restore_preset(self):
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Restore ICOHP matrix preset",
            str(self.default_dir),
            "VASPUI presets (*.vaspui)",
        )
        if not filename:
            return

        try:
            self.load_preset_file(filename)
        except (OSError, ValueError) as error:
            QtWidgets.QMessageBox.warning(self, "Restore preset failed", str(error))

    def color_preset(self):
        """Capture the displayed levels, including edits made on the color bar."""
        colorbar = self.matrix_plots.colorbar
        minimum, maximum = self._normalize_levels(colorbar.levels())
        return {
            "format": PRESET_FORMAT,
            "version": PRESET_VERSION,
            "min_level": minimum,
            "max_level": maximum,
            "color_handles": [
                {"position": float(handle.color_pos), "color": list(handle.color.getRgb())}
                for handle in sorted(colorbar.color_handles, key=lambda item: item.color_pos)
            ],
        }

    def save_preset_file(self, filename):
        contents = json.dumps(self.color_preset(), indent=2, allow_nan=False) + "\n"
        Path(filename).write_text(contents, encoding="utf-8")

    def load_preset_file(self, filename):
        preset = json.loads(Path(filename).read_text(encoding="utf-8"))
        levels, stops = self._validate_color_preset(preset)
        self.matrix_plots.colorbar.setColorHandles(stops)
        self.set_color_levels(levels)

    @classmethod
    def _validate_color_preset(cls, preset):
        """Validate the whole file before changing any display settings."""
        if not isinstance(preset, dict) or preset.get("format") != PRESET_FORMAT:
            raise ValueError("This file is not an ICOHP matrix preset.")
        if preset.get("version") != PRESET_VERSION:
            raise ValueError("Unsupported ICOHP matrix preset version.")

        try:
            levels = cls._normalize_levels((preset["min_level"], preset["max_level"]))
            handles = preset["color_handles"]
            if not isinstance(handles, list) or len(handles) < 2:
                raise ValueError("A preset must contain at least two color handles.")
            stops = []
            for handle in handles:
                position = float(handle["position"])
                if not np.isfinite(position) or not 0.0 <= position <= 1.0:
                    raise ValueError("Color handle positions must be between 0 and 1.")
                color = handle["color"]
                if (not isinstance(color, list) or len(color) != 4
                        or any(type(channel) is not int or not 0 <= channel <= 255
                               for channel in color)):
                    raise ValueError("Handle colors must contain four RGBA integers from 0 to 255.")
                stops.append((position, tuple(color)))
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError("The ICOHP matrix preset contains missing or invalid settings.") from error

        return levels, stops

    def set_color_levels(self, levels):
        self.manual_color_levels = self._normalize_levels(levels)
        self._sync_level_inputs()
        self.update_plot()

    def previous_bond(self):
        self._set_bond_index(self.current_bond_index - 1)

    def next_bond(self):
        self._set_bond_index(self.current_bond_index + 1)

    def _set_bond_index(self, index):
        if self.dataset is None or not self.dataset.bond_count():
            return

        self.current_bond_index = max(
            0,
            min(index, self.dataset.bond_count() - 1),
        )
        self._updating_interaction_selection = True
        self.selected_bond_indices = [self.current_bond_index]
        for box_index, box in enumerate(self.interaction_boxes):
            box.setChecked(box_index == self.current_bond_index)
        self._updating_interaction_selection = False
        self.combination_combo.setEnabled(False)
        if self.interaction_boxes:
            self.interaction_scroll.ensureWidgetVisible(self.interaction_boxes[self.current_bond_index])
        self.update_plot()

    def update_plot(self):
        self._ensure_interaction_list()
        self._selection_color_levels = None
        if self.dataset is None or not self.selected_bond_indices:
            message = "Select one or more interactions" if self.dataset is not None else "No ICOHPLIST data loaded"
            self.matrix_plots.show_empty(message)
            self.matrix_plots.colorbar.setLevels(self._current_color_levels())
            self._clear_structure_highlight()
            if self.dataset is None:
                self._update_empty_info_label()
            else:
                self.info_label.setText(message)
            self._update_navigation_buttons()
            return

        bonds = [self.dataset.get_bond(index) for index in self.selected_bond_indices]
        if len(bonds) == 1:
            _, bond_data, bond_metadata = bonds[0]
            matrix_up, orbitals_1, orbitals_2 = self.matrix_builder.build(bond_data, Spin.up)
            matrix_down, _, _ = self.matrix_builder.build(bond_data, Spin.down)
            self._update_info_label(bond_data, bond_metadata)
        else:
            matrix_up, matrix_down, orbitals_1, orbitals_2 = self.matrix_builder.combine(
                [data for _, data, _ in bonds], self.combination_combo.currentText()
            )
            self._selection_color_levels = SpinMatrixPlots._symmetric_levels(matrix_up, matrix_down)
            self._update_combined_info_label(bonds)

        if orbitals_1 and orbitals_2:
            self.matrix_plots.update(
                matrix_up, matrix_down, orbitals_1, orbitals_2,
                levels=self._current_color_levels(),
            )
        else:
            self.matrix_plots.show_empty("No orbital-resolved data for the selected interactions")
            self.matrix_plots.colorbar.setLevels(self._current_color_levels())
        self._update_navigation_buttons()
        self.refresh_structure_highlight()
        if self.manual_color_levels is None:
            self._sync_level_inputs()
        QtCore.QTimer.singleShot(0, self.matrix_plots.view_all)

    def _current_color_levels(self):
        if self.manual_color_levels is not None:
            return self.manual_color_levels

        if self._selection_color_levels is not None:
            return self._selection_color_levels

        if self.dataset is not None:
            return self.dataset.color_levels

        return -1.0, 1.0

    def _sync_level_inputs(self):
        minimum, maximum = self._current_color_levels()
        self.min_level_input.setValue(minimum)
        self.max_level_input.setValue(maximum)

    @staticmethod
    def _normalize_levels(levels):
        if levels is None:
            return None

        if len(levels) != 2:
            raise ValueError("Color levels must contain exactly two values.")

        minimum, maximum = (float(levels[0]), float(levels[1]))
        if not np.isfinite([minimum, maximum]).all():
            raise ValueError("Color levels must be finite numbers.")
        if not minimum < maximum:
            raise ValueError("Minimum color level must be smaller than maximum color level.")

        return minimum, maximum

    def refresh_structure_highlight(self):
        if self.dataset is None or not self._structure_highlight_active:
            self._clear_structure_highlight()
            return

        metadata = [self.dataset.get_bond(index)[2] for index in self.selected_bond_indices]
        self._update_structure_highlight(metadata)

    def _update_structure_highlight(self, bond_metadata):
        self._clear_structure_highlight(render=False)

        structure_viewer = self._structure_viewer()
        if structure_viewer is None:
            return

        coordinates = self._current_structure_coordinates(structure_viewer)
        if coordinates is None:
            self._render_structure_plot(structure_viewer.plotter)
            return

        pairs = []
        for metadata in bond_metadata:
            indexes = self._bond_atom_indexes(metadata, structure_viewer.data)
            if indexes is None or any(index >= len(coordinates) for index in indexes):
                continue
            point1, point2 = np.asarray(coordinates, dtype=float)[list(indexes)]
            point2 = point2 + self._translation_vector(metadata, structure_viewer.data)
            pairs.append((point1, point2))
        actors = self._structure_highlight_actors_for_pairs(pairs, self._highlight_sphere_radius())

        for actor in actors:
            structure_viewer.plotter.renderer.AddActor(actor)

        self.structure_highlight_actors = actors
        self._render_structure_plot(structure_viewer.plotter)

    def _structure_highlight_actors_for_pairs(self, pairs, radius):
        atoms, bonds = {}, {}
        for point1, point2 in pairs:
            keys = tuple(tuple(np.round(point, 8)) for point in (point1, point2))
            atoms.update(zip(keys, (point1, point2)))
            if keys[0] != keys[1]:
                bonds[tuple(sorted(keys))] = (point1, point2)
        return [self._create_highlight_sphere(point, radius) for point in atoms.values()] + [
            self._create_highlight_bond(*points) for points in bonds.values()
        ]

    def _clear_structure_highlight(self, render=True):
        structure_viewer = self._structure_viewer()
        plotter = getattr(structure_viewer, "plotter", None)
        renderer = getattr(plotter, "renderer", None)

        if renderer is not None:
            for actor in self.structure_highlight_actors:
                try:
                    renderer.RemoveActor(actor)
                except RuntimeError:
                    pass

        self.structure_highlight_actors = []

        if render and plotter is not None:
            self._render_structure_plot(plotter)

    def _structure_viewer(self):
        if self.main_window is not None:
            return getattr(self.main_window, "structure_plot_interactor_widget", None)

        return self.standalone_structure_viewer

    def _structure_geometry_slider(self):
        if self.main_window is not None:
            return getattr(
                getattr(self.main_window, "structure_plot_control_tab", None),
                "geometry_slider",
                None,
            )

        return getattr(self.standalone_structure_control, "geometry_slider", None)

    @staticmethod
    def _main_window_from_parent(parent):
        if hasattr(parent, "structure_plot_interactor_widget"):
            return parent

        return None

    @staticmethod
    def _resolve_show_structure(show_structure):
        if show_structure == "auto":
            return os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen"

        return bool(show_structure)

    def _load_standalone_structure(self, directory=None):
        if (
            self.main_window is not None
            or not self.show_structure
            or self.standalone_structure_container is None
        ):
            return

        structure_dir = Path(directory or self._standalone_structure_dir())
        if not self._has_structure_file(structure_dir):
            self._clear_standalone_structure()
            return

        self._clear_standalone_structure()

        try:
            from structure_controls import StructureControlsWidget
            from structure_plot import StructureViewer
            from vasp_data import VaspData

            data = VaspData(str(structure_dir), parse_doscar=False)
            structure_viewer = StructureViewer(data, parent=self)
            structure_control = StructureControlsWidget(structure_viewer, parent=self)
        except Exception as error:
            print(f"Could not load standalone structure view: {error}")
            return

        structure_control.hide()
        self.standalone_structure_viewer = structure_viewer
        self.standalone_structure_control = structure_control
        self.standalone_structure_layout.addWidget(structure_viewer)
        self.standalone_structure_container.show()
        self.plot_splitter.setSizes([1200, 600])

        slider = self._structure_geometry_slider()
        if slider is not None:
            slider.valueChanged.connect(lambda _value: self.refresh_structure_highlight())

    def _clear_standalone_structure(self):
        if self.standalone_structure_viewer is None:
            return

        self._clear_structure_highlight(render=False)

        self.standalone_structure_layout.removeWidget(self.standalone_structure_viewer)
        self.standalone_structure_viewer.setParent(None)
        self.standalone_structure_viewer.deleteLater()

        if self.standalone_structure_control is not None:
            self.standalone_structure_control.setParent(None)
            self.standalone_structure_control.deleteLater()

        self.standalone_structure_viewer = None
        self.standalone_structure_control = None

        if self.standalone_structure_container is not None:
            self.standalone_structure_container.hide()

    def _standalone_structure_dir(self):
        if self.dataset is not None and getattr(self.dataset, "filename", None):
            return Path(self.dataset.filename).resolve().parent

        return self.default_dir

    @staticmethod
    def _has_structure_file(directory):
        directory = Path(directory)
        return any((directory / filename).is_file() for filename in ("CONTCAR", "POSCAR"))

    def _current_structure_coordinates(self, structure_viewer):
        data = structure_viewer.data
        coordinates_by_step = getattr(data, "outcar_coordinates", None)

        if coordinates_by_step is not None and len(coordinates_by_step) > 0:
            slider = self._structure_geometry_slider()
            index = slider.value() if slider is not None else 0
            index = max(0, min(index, len(coordinates_by_step) - 1))
            return np.asarray(coordinates_by_step[index], dtype=float)

        for attribute in ("coordinates", "init_coordinates"):
            coordinates = getattr(data, attribute, None)
            if coordinates is not None:
                return np.asarray(coordinates, dtype=float)

        return None

    def _bond_atom_indexes(self, bond_metadata, data):
        atom_labels = getattr(data, "atoms_symb_and_num", [])
        atom1_index = self._atom_index_from_label(bond_metadata.get("atom1"), atom_labels)
        atom2_index = self._atom_index_from_label(bond_metadata.get("atom2"), atom_labels)

        if atom1_index is None or atom2_index is None:
            return None

        return atom1_index, atom2_index

    @staticmethod
    def _atom_index_from_label(atom_label, atom_labels):
        if atom_label is None:
            return None

        if isinstance(atom_label, (int, np.integer)):
            if 1 <= atom_label <= len(atom_labels):
                return atom_label - 1
            if 0 <= atom_label < len(atom_labels):
                return atom_label
            return None

        label = str(atom_label).strip().replace(" ", "")
        if not label:
            return None

        normalized_labels = {
            str(atom).strip().replace(" ", ""): index
            for index, atom in enumerate(atom_labels)
        }
        if label in normalized_labels:
            return normalized_labels[label]

        lower_labels = {atom.lower(): index for atom, index in normalized_labels.items()}
        if label.lower() in lower_labels:
            return lower_labels[label.lower()]

        match = re.search(r"(\d+)$", label)
        if match is None:
            return None

        atom_index = int(match.group(1)) - 1
        if 0 <= atom_index < len(atom_labels):
            return atom_index

        return None

    @staticmethod
    def _translation_vector(bond_metadata, data):
        translation = bond_metadata.get("translation", (0, 0, 0))
        try:
            translation = np.asarray(translation, dtype=float)
        except (TypeError, ValueError):
            return np.zeros(3, dtype=float)

        if translation.shape != (3,):
            return np.zeros(3, dtype=float)

        vectors = getattr(data, "unit_cell_vectors", None)
        if callable(vectors):
            vectors = vectors()
        if vectors is None and getattr(data, "poscar", None) is not None:
            vectors = data.poscar.unit_cell_vectors()

        if vectors is None:
            return np.zeros(3, dtype=float)

        try:
            return translation @ np.asarray(vectors, dtype=float)
        except ValueError:
            return np.zeros(3, dtype=float)

    def _highlight_sphere_radius(self):
        structure_control = getattr(self.main_window, "structure_plot_control_tab", None)
        radius = getattr(structure_control, "sphere_radius", None)
        if radius is None:
            structure_viewer = self._structure_viewer()
            radius = getattr(structure_viewer, "sphere_radius", 0.5)

        return max(float(radius) * 1.45, 0.2)

    @staticmethod
    def _create_highlight_sphere(point, radius):
        sphere_source = vtkSphereSource()
        sphere_source.SetRadius(radius)
        sphere_source.SetCenter(float(point[0]), float(point[1]), float(point[2]))
        sphere_source.SetThetaResolution(32)
        sphere_source.SetPhiResolution(32)
        sphere_source.Update()

        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(sphere_source.GetOutputPort())

        actor = vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(0.0, 0.9, 0.0)
        prop.SetSpecular(0.45)
        prop.SetSpecularPower(18)
        prop.SetAmbient(0.35)
        prop.SetDiffuse(0.7)
        prop.SetInterpolationToPhong()
        return actor

    @staticmethod
    def _create_highlight_bond(point1, point2):
        line_source = vtkLineSource()
        line_source.SetPoint1(float(point1[0]), float(point1[1]), float(point1[2]))
        line_source.SetPoint2(float(point2[0]), float(point2[1]), float(point2[2]))
        line_source.Update()

        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(line_source.GetOutputPort())

        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(0.0, 0.9, 0.0)
        actor.GetProperty().SetLineWidth(10)
        return actor

    @staticmethod
    def _render_structure_plot(plotter):
        if hasattr(plotter, "render"):
            plotter.render()
            return

        plotter.renderer.Render()

    def open_cohpcar_for_interaction(self, interaction_key):
        if self.dataset is None:
            return

        interactions = [
            (str(key), interaction_key)
            for index in self.selected_bond_indices
            for key, data, _ in [self.dataset.get_bond(index)]
            if interaction_key in (data.get("orbitals") or {})
        ]
        self._open_cohpcar_interactions(interactions, self.default_dir)

    def _open_cohpcar_interactions(self, interactions, directory):
        if not interactions:
            return

        try:
            from lobster.cohpcar_viewer import open_cohpcar_window
        except ImportError:
            from cohpcar_viewer import open_cohpcar_window

        window = open_cohpcar_window(
            default_dir=directory,
            parent=self,
            structure_viewer=self._structure_viewer(),
            structure_control=(
                getattr(self.main_window, "structure_plot_control_tab", None)
                if self.main_window is not None else self.standalone_structure_control
            ),
            selected_bond_key=interactions[0][0],
            selected_interactions=[interactions[0][1]],
        )
        if len(interactions) > 1 and window.dataset is not None:
            window.clear_plots()
            window.clear_selection()
            for bond_key, interaction_key in interactions:
                key = window.dataset.resolve_interaction_key(bond_key, interaction_key)
                if key is not None:
                    window.selected_by_bond.setdefault(bond_key, []).append(key)
            window._populate_interactions()
            window.add_selected_to_plots()
            average = self.combination_combo.currentText() == "AVERAGE"
            window.show_average_checkbox.setChecked(average)
            window.show_sum_checkbox.setChecked(not average)
        self.cohpcar_plot_windows.append(window)
        window.show()
        window.raise_()
        window.activateWindow()

    def _combined_total_icohp(self, bonds):
        totals = {}
        for spin in (Spin.up, Spin.down):
            values = [metadata.get("total_icohp", {}).get(spin) for _, _, metadata in bonds]
            if values and all(value is not None and np.isfinite(value) for value in values):
                totals[spin] = float(np.mean(values) if self.combination_combo.currentText() == "AVERAGE"
                                     else np.sum(values))
        return totals

    def _update_combined_info_label(self, bonds):
        total_icohp = self._combined_total_icohp(bonds)
        pairs = "; ".join(metadata.get("atom_pair", str(key)) for key, _, metadata in bonds)
        self.info_label.setText(
            f"{self.combination_combo.currentText()} of {len(bonds)} interactions: {pairs}      "
            f"Total ICOHP up: {self._format_spin_icohp(total_icohp, Spin.up)}      "
            f"Total ICOHP down: {self._format_spin_icohp(total_icohp, Spin.down)}\n"
            f"Total ICOHP both spins: {self._format_both_spin_icohp(total_icohp)} eV"
        )

    def _update_info_label(self, bond_data, bond_metadata):
        total_icohp = bond_metadata["total_icohp"]
        self.info_label.setText(
            f"Bond {bond_metadata['atom_pair']}      "
            f"Length: {bond_data['length']:.4f} \u00c5      "
            f"Equivalent bonds: {bond_data['number_of_bonds']}      "
            f"Total ICOHP up: {self._format_spin_icohp(total_icohp, Spin.up)}      "
            f"Total ICOHP down: {self._format_spin_icohp(total_icohp, Spin.down)}\n"
            f"Total ICOHP both spins: {self._format_both_spin_icohp(total_icohp)} eV"
        )

    def _update_empty_info_label(self):
        if self.load_error:
            self.info_label.setText(self.load_error)
            return

        self.info_label.setText("No ICOHPLIST data loaded")

    @staticmethod
    def _format_both_spin_icohp(total_icohp):
        if not isinstance(total_icohp, dict):
            return "n/a"
        values = [total_icohp.get(spin) for spin in (Spin.up, Spin.down)]
        if any(value is None or not np.isfinite(value) for value in values):
            return "n/a"
        return f"{sum(values):.4f}"

    @staticmethod
    def _format_spin_icohp(total_icohp, spin):
        if not isinstance(total_icohp, dict) or spin not in total_icohp:
            return "n/a"

        return f"{total_icohp[spin]:.4f}"

    def _update_navigation_buttons(self):
        if self.dataset is None:
            self.previous_button.setEnabled(False)
            self.next_button.setEnabled(False)
            return

        self.previous_button.setEnabled(self.current_bond_index > 0)
        self.next_button.setEnabled(
            self.current_bond_index < self.dataset.bond_count() - 1
        )

    def closeEvent(self, event):
        self._structure_highlight_active = False
        self._clear_structure_highlight()
        super().closeEvent(event)


def get_initial_icohplist_filename():
    local_filename = Path.cwd() / LOCAL_ICOHPLIST_FILENAME

    if local_filename.is_file():
        return str(local_filename)

    return ICOHPLIST_FILENAME


def load_initial_dataset():
    filename = get_initial_icohplist_filename()

    try:
        return IcohpDataset(filename), None
    except Exception as error:
        return None, f"Could not load {filename}: {error}"


def main():
    app = QtWidgets.QApplication(sys.argv)
    dataset, load_error = load_initial_dataset()
    window = IcohpMatrixViewer(dataset, load_error)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
