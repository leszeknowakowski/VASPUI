import os
import re
import sys
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from html import escape
from itertools import product
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
from pyqtgraph.graphicsItems.LegendItem import ItemSample
from plot_integration import PlotIntegration, tag_curve

try:
    from pymatgen.electronic_structure.core import Spin
    from pymatgen.io.lobster.outputs import Cohpcar, Icohplist, get_orb_from_str
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parents[1]
    third_party = repo_root / "third_party"
    if third_party.is_dir():
        sys.path.insert(0, str(third_party))
    from pymatgen.electronic_structure.core import Spin
    from pymatgen.io.lobster.outputs import Cohpcar, Icohplist, get_orb_from_str


LOCAL_COHPCAR_FILENAME = "COHPCAR.lobster"
TOTAL_INTERACTION_KEY = "__total__"
CLASSIC_DOS_COLORS_ID = "__classic_dos_colors__"

CLASSIC_DOS_COLORS = [
    "#FF6B6B",
    "#FFD93D",
    "#6BCB77",
    "#4D96FF",
    "#F38BA0",
    "#6A4C93",
    "#FFA41B",
    "#00CFC1",
    "#E4572E",
    "#9D4EDD",
]


@dataclass
class CohpBondMetadata:
    bond_key: str
    pair_label: str
    length: float | None = None
    interaction_labels: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CohpPlotEntry:
    bond_key: str
    interaction_key: str


class MajorTicksAxis(pg.AxisItem):
    """Keep automatically spaced major ticks without minor tick levels."""

    def tickValues(self, minVal, maxVal, size):
        return super().tickValues(minVal, maxVal, size)[:1]


class SpinPairSample(ItemSample):
    """Show the two spin pens beside a single interaction label."""

    SAMPLE_WIDTH = 68
    SAMPLE_HEIGHT = 22

    def __init__(self, items):
        super().__init__(next(iter(items.values())))
        self.spin_items = items
        self.line_offset = 36
        self.setMinimumSize(self.SAMPLE_WIDTH, self.SAMPLE_HEIGHT)
        self.setMaximumSize(self.SAMPLE_WIDTH, self.SAMPLE_HEIGHT)
        self.setPreferredSize(self.SAMPLE_WIDTH, self.SAMPLE_HEIGHT)
        self.setToolTip(
            "Top line: spin up; bottom line: spin down" if len(items) == 2
            else "Spin up" if Spin.up in items else "Spin down"
        )

    def boundingRect(self):
        return QtCore.QRectF(0, 0, self.SAMPLE_WIDTH, self.SAMPLE_HEIGHT)

    def sizeHint(self, which, constraint=QtCore.QSizeF()):
        return QtCore.QSizeF(self.SAMPLE_WIDTH, self.SAMPLE_HEIGHT)

    def paint(self, painter, *args):
        x = getattr(self, "line_offset", 0)
        for spin, y in ((Spin.up, 6), (Spin.down, 15)):
            if spin in self.spin_items:
                painter.setPen(self.spin_items[spin].opts["pen"])
                painter.drawLine(x, y if len(self.spin_items) == 2 else 10, x + 20,
                                 y if len(self.spin_items) == 2 else 10)


class InteractionLegendSample(SpinPairSample):
    """One interaction checkbox, shared by both spin swatches."""

    def __init__(self, items, checkbox):
        super().__init__(items)
        self.checkbox = checkbox
        self.proxy = QtWidgets.QGraphicsProxyWidget(self)
        self.proxy.setWidget(checkbox)
        self.proxy.setPos(0, 0)
        checkbox.setFixedSize(22, 22)

    def mouseClickEvent(self, event):
        # Swatch clicks use the same whole-interaction toggle as the checkbox.
        if event.button() == QtCore.Qt.LeftButton:
            self.checkbox.click()
            event.accept()


class ClickableLegendLabel(pg.LabelItem):
    sigClicked = QtCore.Signal()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setAcceptedMouseButtons(QtCore.Qt.LeftButton)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.item.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        self.item.setTextInteractionFlags(QtCore.Qt.NoTextInteraction)

    def mouseClickEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            event.accept()
            self.sigClicked.emit()


class CohpLegendItem(pg.LegendItem):
    def addItem(self, item, name):
        if not isinstance(item, SpinPairSample):
            return super().addItem(item, name)
        label = ClickableLegendLabel(
            name, color=self.opts["labelTextColor"], justify="left",
            size=self.opts["labelTextSize"], bold=False,
        )
        self.items.append((item, label))
        self._addItemToLayout(item, label)
        self.updateSize()


class CohpcarDataset:
    """Small adapter over pymatgen's Cohpcar object for UI selection."""

    HEADER_PATTERN = re.compile(
        r"^\s*No\.(?P<bond>\d+):(?P<body>.*?)\((?P<length>[-+0-9.eE]+)\)\s*$"
    )

    def __init__(self, filename):
        self.filename = Path(filename)
        self.cohpcar = Cohpcar(filename=str(self.filename))
        self.energies = np.asarray(self.cohpcar.energies)
        self.cohp_data = self.cohpcar.cohp_data
        self.orb_res_cohp = self.cohpcar.orb_res_cohp or {}
        self.bond_keys = [
            key for key in self.cohp_data.keys() if key != "average"
        ]
        self.metadata = self._read_header_metadata()
        self.icohp_data = self._read_icohplist()

        if not self.bond_keys:
            raise ValueError(f"No bonds found in COHPCAR file: {filename}")

    def _read_icohplist(self):
        filename = self.filename.with_name(
            self.filename.name.replace("COHPCAR", "ICOHPLIST", 1)
            if "COHPCAR" in self.filename.name else "ICOHPLIST.lobster"
        )
        if not filename.is_file():
            return {}
        try:
            return Icohplist(filename=str(filename)).icohplist
        except Exception as error:
            warnings.warn(f"Could not load optional ICOHP values from {filename}: {error}", stacklevel=2)
            return {}

    def interaction_icohp(self, bond_key, interaction_key, spin=None):
        """Return ICOHP at EF for a spin, or its spin sum when unspecified."""
        bond_data = getattr(self, "icohp_data", {}).get(str(bond_key))
        if bond_data is None:
            return None
        length = self._metadata_for_bond(bond_key).length
        if length is not None and not np.isclose(
            bond_data.get("length", length), length, atol=1e-4, rtol=0
        ):
            return None
        if interaction_key == TOTAL_INTERACTION_KEY:
            values = bond_data.get("icohp", {})
        else:
            key = self._normalize_interaction_key(interaction_key)
            orbital_data = next(
                (data for candidate, data in (bond_data.get("orbitals") or {}).items()
                 if self._normalize_interaction_key(candidate) == key),
                {},
            )
            values = orbital_data.get("icohp", {})
        if not values:
            return None
        if spin is not None and spin not in values:
            return None
        value = float(values[spin]) if spin is not None else sum(float(value) for value in values.values())
        return value if np.isfinite(value) else None

    def icohp_label(self, entries, summed=False):
        if not getattr(self, "icohp_data", {}):
            return ""
        prefix = "Sum ICOHP" if summed else "ICOHP"
        spins = [Spin.up]
        if any(
            Spin.down in data.get("icohp", {})
            for bond in self.icohp_data.values()
            for data in [bond, *(bond.get("orbitals") or {}).values()]
        ):
            spins.append(Spin.down)
        labels = []
        for spin in spins:
            values = [self.interaction_icohp(entry.bond_key, entry.interaction_key, spin) for entry in entries]
            arrow = "↑" if spin == Spin.up else "↓"
            if not values or any(value is None for value in values):
                labels.append(f"{prefix} {arrow}: N/A")
                continue
            value = sum(values)
            if abs(value) < 0.005:
                value = 0.0
            labels.append(f"{prefix} {arrow}: {value:.2f} eV")
        return " | " + " | ".join(labels)

    def _read_header_metadata(self):
        metadata: dict[str, CohpBondMetadata] = {}

        try:
            lines = self.filename.read_text(encoding="utf-8").splitlines()
        except OSError:
            return metadata

        if len(lines) < 3:
            return metadata

        try:
            number_of_header_entries = int(lines[1].split()[0]) - 1
        except (IndexError, ValueError):
            return metadata

        for line in lines[3 : 3 + number_of_header_entries]:
            parsed = self._parse_header_line(line)
            if parsed is None:
                continue

            bond_key, pair_label, length, interaction_key, interaction_label = parsed
            bond_metadata = metadata.setdefault(
                bond_key,
                CohpBondMetadata(
                    bond_key=bond_key,
                    pair_label=pair_label,
                    length=length,
                ),
            )

            if interaction_key is None:
                bond_metadata.pair_label = pair_label
                bond_metadata.length = length
            else:
                bond_metadata.interaction_labels[interaction_key] = interaction_label

        return metadata

    @classmethod
    def _parse_header_line(cls, line):
        match = cls.HEADER_PATTERN.match(line)
        if match is None:
            return None

        body = match.group("body")
        if "->" not in body:
            return None

        left_site, right_site = body.split("->", maxsplit=1)
        left_atom, left_orbital = cls._split_atom_orbital(left_site)
        right_atom, right_orbital = cls._split_atom_orbital(right_site)
        bond_key = match.group("bond")
        length = float(match.group("length"))
        pair_label = f"{left_atom} -> {right_atom}"

        if left_orbital is None or right_orbital is None:
            return bond_key, pair_label, length, None, None

        interaction_key = cls._orbital_key(left_orbital, right_orbital)
        interaction_label = (
            f"{left_atom}[{left_orbital}] -> {right_atom}[{right_orbital}]"
        )
        return bond_key, pair_label, length, interaction_key, interaction_label

    @staticmethod
    def _split_atom_orbital(site):
        site = site.strip()
        if "[" not in site:
            return site, None

        atom, orbital = site.split("[", maxsplit=1)
        return atom, orbital.rstrip("]")

    @staticmethod
    def _orbital_key(left_orbital, right_orbital):
        try:
            return get_orb_from_str([left_orbital, right_orbital])[0]
        except Exception:
            return f"{left_orbital}-{right_orbital}".replace("_", "")

    def bond_count(self):
        return len(self.bond_keys)

    def bond_display_label(self, bond_key):
        metadata = self._metadata_for_bond(bond_key)
        if metadata.length is None:
            return f"No.{bond_key}: {metadata.pair_label}"
        return f"No.{bond_key}: {metadata.pair_label} ({metadata.length:.4f} A)"

    def interaction_keys(self, bond_key):
        keys = []
        if self._has_total_curve(bond_key):
            keys.append(TOTAL_INTERACTION_KEY)

        keys.extend(self.orb_res_cohp.get(bond_key, {}).keys())
        return keys

    def interaction_label(self, bond_key, interaction_key):
        metadata = self._metadata_for_bond(bond_key)

        if interaction_key == TOTAL_INTERACTION_KEY:
            return f"Total {metadata.pair_label}"

        return metadata.interaction_labels.get(interaction_key, interaction_key)

    def interaction_curves(self, bond_key, interaction_key):
        if interaction_key == TOTAL_INTERACTION_KEY:
            return self.cohp_data[bond_key]["COHP"]

        return self.orb_res_cohp[bond_key][interaction_key]["COHP"]

    def bond_points(self, bond_key, coordinates, lattice=None):
        """Locate a bond in the current geometry, including its periodic image."""
        bond = self.cohp_data.get(bond_key, {})
        sites = bond.get("sites")
        if sites is None or len(sites) != 2:
            return None
        if any(index < 0 or index >= len(coordinates) for index in sites):
            return None
        points = np.array([coordinates[index] for index in sites], dtype=float)
        if not np.isfinite(points).all():
            return None
        if lattice is None:
            return points

        lattice = np.asarray(lattice, dtype=float)
        if lattice.shape != (3, 3) or not np.isfinite(lattice).all():
            return points
        length = bond.get("length")
        companion = getattr(self, "icohp_data", {}).get(bond_key, {})
        translation = companion.get("translation")
        if translation is not None and length is not None and np.isclose(
            companion.get("length", -1), length, atol=1e-4, rtol=0
        ):
            translation = np.asarray(translation, dtype=float)
            if translation.shape == (3,):
                points[1] += translation @ lattice
                return points

        # Older COHPCAR headers omit cell translations. Prefer the image whose
        # distance matches the reported bond length; keep the in-cell bond on ties.
        if length is not None and not np.isclose(np.linalg.det(lattice), 0):
            delta = points[1] - points[0]
            center = -np.rint(np.linalg.solve(lattice.T, delta)).astype(int)
            translations = np.array(list(product((-1, 0, 1), repeat=3))) + center
            shifts = translations @ lattice
            errors = np.abs(np.linalg.norm(delta + shifts, axis=1) - length)
            order = np.lexsort((np.linalg.norm(shifts, axis=1), np.round(errors, 6)))
            points[1] += shifts[order[0]]
        return points

    def interaction_sites(self, bond_key, interaction_key):
        """Read atom/orbital identities from the original COHPCAR header labels."""
        metadata = self._metadata_for_bond(bond_key)
        if interaction_key == TOTAL_INTERACTION_KEY:
            label = metadata.pair_label
        else:
            label = metadata.interaction_labels.get(interaction_key, "")
        if "->" not in label:
            return None
        return tuple(self._split_atom_orbital(site) for site in label.split("->", 1))

    @staticmethod
    def compact_orbital_labels(orbitals):
        """Collapse complete shells, preserving principal numbers and partial shells."""
        shells = {}
        for orbital in sorted(set(orbitals)):
            match = re.fullmatch(r"(\d*[spdf])(.*)", orbital)
            if match is None:
                shells.setdefault(orbital, []).append(orbital)
            else:
                shells.setdefault(match[1], []).append(orbital)
        components = {
            "s": {""},
            "p": {"x", "y", "z"},
            "d": {"xy", "yz", "z2", "xz", "x2-y2"},
            "f": {"y(3x2-y2)", "xyz", "yz2", "z3", "xz2", "z(x2-y2)", "x(x2-3y2)"},
        }
        labels = []
        ordered_shells = sorted(
            shells,
            key=lambda shell: (
                "spdf".find(shell[-1]) if shell[-1] in "spdf" else 4,
                shell,
            ),
        )
        for shell in ordered_shells:
            values = shells[shell]
            suffixes = {value[len(shell):].replace("_", "").replace("^", "") for value in values}
            if shell[-1] in components and suffixes == components[shell[-1]]:
                labels.append(shell)
            else:
                labels.extend(values)
        return " ".join(labels)

    def selection_label(self, entries):
        """Factor only actual selected pairs; never imply unselected cross terms."""
        bonds = {}
        for entry in entries:
            bonds.setdefault(entry.bond_key, []).append(entry)
        labels = []
        for bond_key, bond_entries in bonds.items():
            rows = {}
            for entry in bond_entries:
                sites = self.interaction_sites(bond_key, entry.interaction_key)
                if sites is None:
                    labels.append(self.interaction_label(bond_key, entry.interaction_key))
                    continue
                (left_atom, left_orb), (right_atom, right_orb) = sites
                if left_orb is None or right_orb is None:
                    labels.append(f"{left_atom} ↔ {right_atom} (total)")
                else:
                    rows.setdefault((left_atom, right_atom), {}).setdefault(left_orb, set()).add(right_orb)

            for (left_atom, right_atom), selected in rows.items():
                available_left, available_right = set(), set()
                for key in self.interaction_keys(bond_key):
                    sites = self.interaction_sites(bond_key, key)
                    if sites and sites[0][1] is not None and sites[1][1] is not None:
                        available_left.add(sites[0][1])
                        available_right.add(sites[1][1])
                groups = {}
                for left_orb, right_orbs in selected.items():
                    groups.setdefault(frozenset(right_orbs), []).append(left_orb)
                for right_orbs, left_orbs in groups.items():
                    left_label = "" if len(available_left) > 1 and set(left_orbs) == available_left else self.compact_orbital_labels(left_orbs)
                    right_label = "" if len(available_right) > 1 and right_orbs == available_right else self.compact_orbital_labels(right_orbs)
                    labels.append(f"{left_atom} {left_label}".rstrip() + " ↔ " + f"{right_atom} {right_label}".rstrip())
        return "Sum " + "; ".join(labels) + self.icohp_label(entries, summed=True)

    def resolve_interaction_key(self, bond_key, interaction_key):
        if interaction_key == TOTAL_INTERACTION_KEY:
            return interaction_key if self._has_total_curve(bond_key) else None

        orbital_data = self.orb_res_cohp.get(bond_key, {})
        if interaction_key in orbital_data:
            return interaction_key

        normalized_key = self._normalize_interaction_key(interaction_key)
        for candidate in orbital_data:
            if self._normalize_interaction_key(candidate) == normalized_key:
                return candidate

        return None

    @staticmethod
    def _normalize_interaction_key(interaction_key):
        return interaction_key.replace("_", "").replace("^", "")

    def _has_total_curve(self, bond_key):
        bond_data = self.cohp_data.get(bond_key, {})
        return bool(bond_data.get("COHP"))

    def _metadata_for_bond(self, bond_key):
        if bond_key in self.metadata:
            return self.metadata[bond_key]

        bond_data = self.cohp_data.get(bond_key, {})
        sites = bond_data.get("sites", ())

        if len(sites) >= 2:
            pair_label = f"site {sites[0] + 1} -> site {sites[1] + 1}"
        else:
            pair_label = f"Bond {bond_key}"

        return CohpBondMetadata(
            bond_key=bond_key,
            pair_label=pair_label,
            length=bond_data.get("length"),
        )


class CohpcarPlotWindow(QtWidgets.QMainWindow):
    """Window for plotting COHPCAR total and orbital-resolved interactions."""

    PLOT_LINEWIDTH = 2.2
    SUM_LINEWIDTH = 3.2
    AVERAGE_LINEWIDTH = 3.2
    SPIN_DOWN_ALPHA = 115
    SUM_SPIN_UP_COLOR = "#808080"
    SUM_SPIN_DOWN_COLOR = "#d3d3d3"
    AVERAGE_SPIN_UP_COLOR = "#ffb347"
    AVERAGE_SPIN_DOWN_COLOR = "#ffe0a6"
    PLOT_BACKGROUND = "#11161c"
    AXIS_COLOR = "#dce5ee"
    GRID_COLOR = "#405064"

    def __init__(
        self,
        dataset=None,
        default_dir=None,
        parent=None,
        selected_bond_key=None,
        selected_interactions=None,
        structure_viewer=None,
        structure_control=None,
    ):
        super().__init__(parent)
        self.structure_viewer = structure_viewer or getattr(parent, "structure_plot_interactor_widget", None)
        self.structure_control = structure_control or getattr(parent, "structure_plot_control_tab", None)
        self.structure_highlight_actors = []
        self._highlight_plotter = None
        self._highlight_active = True
        self.dataset = dataset
        self.default_dir = Path(default_dir or Path.cwd())
        self.selected_bond_key = selected_bond_key
        self.selected_interactions = list(selected_interactions or [])
        self.selected_by_bond: dict[str, list[str]] = {}
        self.interaction_boxes = []
        self.interaction_buttons = {}
        self._interaction_button_groups = []
        self.updating_checkboxes = False
        self.plot_entries: list[CohpPlotEntry] = []
        self.legend_entries: list[CohpPlotEntry] = []
        self.legend_checkboxes = {}
        self._legend_redraw_timer = QtCore.QTimer(self)
        self._legend_redraw_timer.setSingleShot(True)
        self._legend_redraw_timer.timeout.connect(self.redraw_active_plots)
        self.selection_sums: list[tuple[CohpPlotEntry, ...]] = []
        self.plot_legends = []
        self.selected_curve_key = None
        self._plotted_curve_items = []
        self._legend_curve_items = []
        self.region = None
        self.current_region = (-5.0, 5.0)
        self.updating_region = False

        self._setup_window()
        self._setup_controls()
        self._setup_plot()
        self._connect_signals()
        self._connect_structure_signals()

        if self.dataset is not None:
            self._populate_bonds()

    def _setup_window(self):
        self.setObjectName("cohpcarViewer")
        self.setWindowTitle("COHPCAR Viewer")
        self.resize(1300, 850)
        self.setStyleSheet(COHPCAR_VIEWER_STYLESHEET)

        central_widget = QtWidgets.QWidget()
        central_widget.setObjectName("cohpcarCentral")
        self.setCentralWidget(central_widget)
        self.main_layout = QtWidgets.QVBoxLayout(central_widget)
        self.main_layout.setContentsMargins(8, 8, 8, 8)
        self.main_layout.setSpacing(8)

    def _setup_controls(self):
        top_controls = QtWidgets.QHBoxLayout()
        self.main_layout.addLayout(top_controls)

        self.open_file_button = QtWidgets.QPushButton("Open COHPCAR")
        top_controls.addWidget(self.open_file_button)

        top_controls.addWidget(QtWidgets.QLabel("Bond"))
        self.bond_combo = QtWidgets.QComboBox()
        self.bond_combo.setMinimumWidth(280)
        top_controls.addWidget(self.bond_combo)

        top_controls.addWidget(QtWidgets.QLabel("Colors"))
        self.color_combo = QtWidgets.QComboBox()
        self._populate_color_combo()
        top_controls.addWidget(self.color_combo)

        self.plot_button = QtWidgets.QPushButton("Add plot")
        self.plot_button.setToolTip("Add checked interactions across all bonds and their spin-resolved sum")
        top_controls.addWidget(self.plot_button)

        self.show_sum_checkbox = QtWidgets.QCheckBox("Show SUM plots")
        self.show_sum_checkbox.setChecked(True)
        self.show_sum_checkbox.setToolTip("Show or hide spin-resolved SUM curves on both plots")
        top_controls.addWidget(self.show_sum_checkbox)

        self.show_average_checkbox = QtWidgets.QCheckBox("Show average")
        self.show_average_checkbox.setToolTip(
            "Average all plotted interactions once each, separately for spin up and spin down"
        )
        top_controls.addWidget(self.show_average_checkbox)

        self.clear_selection_button = QtWidgets.QPushButton("Clear selection")
        self.clear_selection_button.setToolTip("Clear checkbox selections across all bonds")
        top_controls.addWidget(self.clear_selection_button)

        self.clear_button = QtWidgets.QPushButton("Clear plots")
        top_controls.addWidget(self.clear_button)

        top_controls.addStretch()

        self.info_label = QtWidgets.QLabel("No COHPCAR data loaded")
        self.info_label.setWordWrap(True)
        self.main_layout.addWidget(self.info_label)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.main_layout.addWidget(splitter, 1)

        self.interaction_widget = QtWidgets.QWidget()
        self.interaction_widget.setObjectName("cohpcarInteractionList")
        self.interaction_layout = QtWidgets.QVBoxLayout(self.interaction_widget)
        self.interaction_layout.setAlignment(QtCore.Qt.AlignTop)
        self.interaction_selection_panel = QtWidgets.QWidget()
        self.interaction_selection_layout = QtWidgets.QVBoxLayout(self.interaction_selection_panel)
        self.interaction_selection_layout.setContentsMargins(0, 0, 0, 0)
        self.interaction_layout.addWidget(self.interaction_selection_panel)

        interaction_scroll = QtWidgets.QScrollArea()
        interaction_scroll.setWidgetResizable(True)
        interaction_scroll.setWidget(self.interaction_widget)
        self.interaction_scroll = interaction_scroll

        left_panel = QtWidgets.QWidget()
        left_panel.setObjectName("cohpcarSidePanel")
        left_layout = QtWidgets.QVBoxLayout(left_panel)
        spin_controls = QtWidgets.QHBoxLayout()
        spin_controls.addWidget(QtWidgets.QLabel("Spin"))
        self.spin_combo = QtWidgets.QComboBox()
        self.spin_combo.addItem("Both", "both")
        self.spin_combo.addItem("Spin up", "up")
        self.spin_combo.addItem("Spin down", "down")
        self.spin_combo.setToolTip("Choose which spin channels to display in both plots")
        spin_controls.addWidget(self.spin_combo, 1)
        left_layout.addLayout(spin_controls)
        left_layout.addWidget(QtWidgets.QLabel("Interactions"))
        self.highlight_bonds_checkbox = QtWidgets.QCheckBox("Highlight bonds in 3D")
        self.highlight_bonds_checkbox.setChecked(True)
        self.highlight_bonds_checkbox.setEnabled(self.structure_viewer is not None)
        self.highlight_bonds_checkbox.setToolTip(
            "Show plotted bonds and their atoms in blue with larger radii in the 3D view"
        )
        left_layout.addWidget(self.highlight_bonds_checkbox)
        left_layout.addWidget(interaction_scroll)
        self.export_pdf_button = QtWidgets.QPushButton("Export PDF")
        self.export_pdf_button.setToolTip("Export the bounded plot, including curves and legend")
        self.copy_svg_button = QtWidgets.QPushButton("Copy SVG")
        self.copy_svg_button.setToolTip("Copy the bounded plot as SVG and text, without backgrounds or grid")
        export_controls = QtWidgets.QHBoxLayout()
        export_controls.addWidget(self.export_pdf_button)
        export_controls.addWidget(self.copy_svg_button)
        left_layout.addLayout(export_controls)
        self.integration_layout = left_layout
        splitter.addWidget(left_panel)

        self.plot_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.full_range_plot = pg.PlotWidget(background=self.PLOT_BACKGROUND)
        self.bounded_plot = pg.PlotWidget(
            background=self.PLOT_BACKGROUND,
            axisItems={name: MajorTicksAxis(orientation=name) for name in ("bottom", "left")},
        )
        self.plot_splitter.addWidget(self.full_range_plot)
        self.plot_splitter.addWidget(self.bounded_plot)
        self.plot_splitter.setStretchFactor(0, 2)
        self.plot_splitter.setStretchFactor(1, 3)

        splitter.addWidget(self.plot_splitter)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 4)

    def _populate_color_combo(self):
        self.color_combo.addItem("Classic DOS colors", CLASSIC_DOS_COLORS_ID)

        preferred_colormaps = [
            "turbo",
            "viridis",
            "plasma",
            "inferno",
            "magma",
            "cividis",
            "CET-L17",
            "CET-L4",
            "CET-D1A",
        ]

        try:
            available = set(pg.colormap.listMaps())
        except Exception:
            available = set()

        added = set()
        for name in preferred_colormaps:
            if not available or name in available:
                self.color_combo.addItem(name, name)
                added.add(name)

        for name in sorted(available):
            if name in added:
                continue
            self.color_combo.addItem(name, name)

    def _setup_plot(self):
        for title, plot_widget in (
            ("Full COHP range", self.full_range_plot),
            ("Bounded COHP range", self.bounded_plot),
        ):
            plot_widget.setBackground(self.PLOT_BACKGROUND)
            plot_item = plot_widget.getPlotItem()
            plot_item.setTitle(title, color=self.AXIS_COLOR)
            plot_item.setLabel("bottom", "COHP")
            plot_item.setLabel("left", "Energy", units="eV")
            plot_item.showGrid(x=False, y=False)

            for axis_name in ("bottom", "left"):
                axis = plot_item.getAxis(axis_name)
                axis.setPen(pg.mkPen(self.AXIS_COLOR))
                axis.setTextPen(pg.mkPen(self.AXIS_COLOR))

            action_class = getattr(QtGui, "QAction", None) or QtWidgets.QAction
            export_action = action_class("Export to PDF", plot_widget)
            export_action.triggered.connect(
                lambda checked=False, plot=plot_widget: self.export_to_pdf(plot)
            )
            plot_widget.getViewBox().menu.addAction(export_action)

        self.bounded_plot.sigRangeChanged.connect(self.update_region_from_bounded_plot)
        self._reset_plot_overlays()
        self.integration = PlotIntegration(self.bounded_plot, self, "COHP integrals", "eV")
        self.integrate_button = self.integration.button
        self.integration_layout.addWidget(self.integrate_button)

    def _connect_signals(self):
        self.open_file_button.clicked.connect(self.open_file)
        self.bond_combo.currentIndexChanged.connect(self._bond_changed)
        self.color_combo.currentIndexChanged.connect(self.redraw_active_plots)
        self.spin_combo.currentIndexChanged.connect(self.redraw_active_plots)
        self.plot_button.clicked.connect(self.add_selected_to_plots)
        self.show_sum_checkbox.toggled.connect(self.redraw_active_plots)
        self.show_average_checkbox.toggled.connect(self.redraw_active_plots)
        self.highlight_bonds_checkbox.toggled.connect(self.refresh_structure_highlights)
        self.clear_selection_button.clicked.connect(self.clear_selection)
        self.clear_button.clicked.connect(self.clear_plots)
        self.export_pdf_button.clicked.connect(lambda: self.export_to_pdf())
        self.copy_svg_button.clicked.connect(lambda: self.copy_plot_svg())

    def copy_plot_svg(self, plot_widget=None):
        """Copy a transparent SVG and its UTF-8 text for clipboard forwarding."""
        plot_widget = self.bounded_plot if plot_widget is None else plot_widget
        if not plot_widget.listDataItems():
            self.info_label.setText("Add plots before copying SVG")
            return None
        try:
            from pyqtgraph.exporters import SVGExporter

            with self._pdf_export_style(plot_widget):
                svg_data = SVGExporter(plot_widget.getPlotItem()).export(toBytes=True)
            mime = QtCore.QMimeData()
            mime.setData("image/svg+xml", QtCore.QByteArray(svg_data))
            mime.setText(svg_data.decode("utf-8"))
            QtWidgets.QApplication.clipboard().setMimeData(mime)
        except Exception as error:
            QtWidgets.QMessageBox.warning(self, "SVG copy failed", str(error))
            return None
        self.info_label.setText("Copied SVG to clipboard")
        return svg_data

    def export_to_pdf(self, plot_widget=None, filename=None):
        """Export the current plot with the same vector PDF backend as LCFO DOS."""
        plot_widget = self.bounded_plot if plot_widget is None else plot_widget
        if not plot_widget.listDataItems():
            self.info_label.setText("Add plots before exporting PDF")
            return None

        if filename is None:
            plot_name = "full" if plot_widget is self.full_range_plot else "bounded"
            filename, _ = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Export COHPCAR plot to PDF",
                str(self.default_dir / f"COHPCAR_{plot_name}.pdf"),
                "PDF Files (*.pdf);;All Files (*)",
            )
        if not filename:
            return None

        output_path = Path(filename)
        if output_path.suffix.lower() != ".pdf":
            output_path = Path(str(output_path) + ".pdf")
        try:
            from dos_plot_widget import PDFExporter

            with self._pdf_export_style(plot_widget):
                PDFExporter(plot_widget.getPlotItem()).export(filename=str(output_path))
        except Exception as error:
            QtWidgets.QMessageBox.warning(self, "PDF export failed", str(error))
            return None

        self.info_label.setText(f"Exported PDF: {output_path}")
        return output_path

    @contextmanager
    def _pdf_export_style(self, plot_widget):
        """Remove screen-only decoration and restore it even if export fails."""
        plot = plot_widget.getPlotItem()
        background = plot_widget.backgroundBrush()
        axes = []
        for axis_name in ("left", "bottom", "right", "top"):
            axis = plot.getAxis(axis_name)
            axes.append((axis, axis.grid, axis.pen(), axis.textPen(), dict(axis.labelStyle)))
        title_options = dict(plot.titleLabel.opts)
        legend = self.plot_legends[0 if plot_widget is self.full_range_plot else 1]
        legend_brush, legend_pen = legend.brush(), legend.pen()
        legend_labels = [(label, dict(label.opts)) for _, label in legend.items]
        region_visible = self.region.isVisible() if self.region is not None else False
        try:
            plot_widget.setBackground(None)
            for axis, *_ in axes:
                axis.setGrid(False)
                axis.setPen(pg.mkPen("#202020"))
                axis.setTextPen(pg.mkPen("#202020"))
            plot.titleLabel.setText(plot.titleLabel.text, color="#202020")
            legend.setBrush(pg.mkBrush(None))
            legend.setPen(pg.mkPen(None))
            for label, _ in legend_labels:
                label.setText(label.text, color="#202020")
            if plot_widget is self.full_range_plot and self.region is not None:
                self.region.hide()
            yield
        finally:
            plot_widget.setBackground(background)
            for axis, grid, pen, text_pen, label_style in axes:
                axis.setGrid(grid)
                axis.setPen(pen)
                axis.setTextPen(text_pen)
                axis.labelStyle = label_style
                axis.label.setHtml(axis.labelString())
            plot.titleLabel.setText(plot.titleLabel.text, **title_options)
            legend.setBrush(legend_brush)
            legend.setPen(legend_pen)
            for label, options in legend_labels:
                label.setText(label.text, **options)
            if self.region is not None:
                self.region.setVisible(region_visible)

    def open_file(self):
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open COHPCAR file",
            str(self.default_dir),
            "COHPCAR files (COHPCAR.lobster *.lobster);;All files (*)",
        )

        if filename:
            self.load_file(filename)

    def load_file(self, filename, selected_bond_key=None, selected_interactions=None):
        self.selected_curve_key = None
        self.selected_by_bond = {}
        try:
            self.dataset = CohpcarDataset(filename)
        except Exception as error:
            self.dataset = None
            self.info_label.setText(f"Could not load {filename}: {error}")
            self._populate_bonds()
            QtWidgets.QMessageBox.warning(self, "Load failed", self.info_label.text())
            return

        self.default_dir = Path(filename).resolve().parent
        self.selected_bond_key = selected_bond_key
        self.selected_interactions = list(selected_interactions or [])
        self.plot_entries = []
        self.legend_entries = []
        self.selection_sums = []
        self._populate_bonds()

        if selected_bond_key is not None and selected_interactions:
            self.add_selected_to_plots()
        else:
            self.redraw_active_plots()

    def _populate_bonds(self):
        self.bond_combo.blockSignals(True)
        self.bond_combo.clear()

        if self.dataset is None:
            self.bond_combo.blockSignals(False)
            self._clear_interaction_boxes()
            self.clear_plots()
            return

        for bond_key in self.dataset.bond_keys:
            self.bond_combo.addItem(
                self.dataset.bond_display_label(bond_key),
                bond_key,
            )

        selected_index = self._bond_index(self.selected_bond_key)
        self.bond_combo.setCurrentIndex(selected_index)
        self.bond_combo.blockSignals(False)
        bond_key = self.current_bond_key()
        self.selected_by_bond[str(bond_key)] = self._resolved_selected_interactions(bond_key)
        self._populate_interactions()

    def _bond_index(self, bond_key):
        if self.dataset is None or bond_key is None:
            return 0

        for index, key in enumerate(self.dataset.bond_keys):
            if str(key) == str(bond_key):
                return index

        return 0

    def _bond_changed(self):
        self._populate_interactions()

    def _populate_interactions(self):
        self._clear_interaction_boxes()

        if self.dataset is None:
            self.info_label.setText("No COHPCAR data loaded")
            return

        bond_key = self.current_bond_key()
        if bond_key is None:
            return

        selected_keys = self.selected_by_bond.get(str(bond_key), [])
        self.selected_interactions = list(selected_keys)
        self.updating_checkboxes = True

        for interaction_key in self.dataset.interaction_keys(bond_key):
            box = QtWidgets.QCheckBox(
                self.dataset.interaction_label(bond_key, interaction_key)
            )
            box.setProperty("interaction_key", interaction_key)
            box.setChecked(interaction_key in selected_keys)
            box.stateChanged.connect(self.plot_selected)
            self.interaction_layout.addWidget(box)
            self.interaction_boxes.append(box)

        self.updating_checkboxes = False
        self._populate_interaction_buttons()
        self._update_selection_info()

    def _populate_interaction_buttons(self):
        groups = {}
        for bond_key in self.dataset.bond_keys:
            for key in self.dataset.interaction_keys(bond_key):
                if key == TOTAL_INTERACTION_KEY:
                    continue
                entry = CohpPlotEntry(str(bond_key), key)
                sites = self.dataset.interaction_sites(bond_key, key)
                for atom, orbital in sites or ():
                    if orbital is not None:
                        entries = groups.setdefault(atom, {}).setdefault(orbital, [])
                        if entry not in entries:
                            entries.append(entry)

        for atom, orbitals in groups.items():
            group = QtWidgets.QGroupBox(atom)
            grid = QtWidgets.QGridLayout(group)
            atom_entries = tuple(dict.fromkeys(entry for entries in orbitals.values() for entry in entries))
            button = self._interaction_toggle_button("All orbitals", atom_entries, (atom, None))
            grid.addWidget(button, 0, 0, 1, 3)
            families = {}
            for orbital, entries in orbitals.items():
                match = re.match(r"^\d*([spdf])", orbital)
                if match:
                    families.setdefault(match[1], []).append((orbital, entries))
            selectors = []
            for family, members in families.items():
                if len(members) > 1:
                    entries = tuple(dict.fromkeys(entry for _, entries in members for entry in entries))
                    selectors.append((f"{family} (all)", entries, (atom, f"__family_{family}")))
            selectors.extend((orbital, tuple(entries), (atom, orbital)) for orbital, entries in orbitals.items())
            for index, (text, entries, key) in enumerate(selectors):
                grid.addWidget(self._interaction_toggle_button(text, entries, key), 1 + index // 3, index % 3)
            self.interaction_selection_layout.addWidget(group)
        self.interaction_selection_panel.setVisible(bool(groups))
        if groups:
            self.interaction_scroll.setMinimumWidth(
                self.interaction_selection_panel.minimumSizeHint().width() + 48
            )
        self._update_interaction_buttons()

    def _interaction_toggle_button(self, text, entries, key):
        button = QtWidgets.QPushButton(text)
        button.setCheckable(True)
        atom, _ = key
        label = f"{atom} {text}"
        button.setToolTip(
            f"Toggle all {len(entries)} interactions for {label} across all bonds; deselect if all are selected"
        )
        button.clicked.connect(lambda checked=False, targets=entries: self._toggle_interaction_entries(targets))
        self.interaction_buttons[key] = button
        self._interaction_button_groups.append((button, entries))
        return button

    def _toggle_interaction_entries(self, entries):
        selected = {CohpPlotEntry(bond, key) for bond, keys in self.selected_by_bond.items() for key in keys}
        checked = not all(entry in selected for entry in entries)
        targets = {}
        for entry in entries:
            targets.setdefault(entry.bond_key, set()).add(entry.interaction_key)
        for bond_key, keys in targets.items():
            selected_keys = set(self.selected_by_bond.get(bond_key, []))
            if checked:
                selected_keys.update(keys)
            else:
                selected_keys.difference_update(keys)
            self.selected_by_bond[bond_key] = [
                key for key in self.dataset.interaction_keys(bond_key) if key in selected_keys
            ]
        self._sync_plotted_selection(entries)
        current_keys = self.selected_by_bond.get(str(self.current_bond_key()), [])
        self.updating_checkboxes = True
        try:
            for box in self.interaction_boxes:
                box.setChecked(box.property("interaction_key") in current_keys)
        finally:
            self.updating_checkboxes = False
        self.plot_selected()

    def _update_interaction_buttons(self):
        selected = {CohpPlotEntry(bond, key) for bond, keys in self.selected_by_bond.items() for key in keys}
        for button, entries in self._interaction_button_groups:
            button.setChecked(all(entry in selected for entry in entries))

    def _resolved_selected_interactions(self, bond_key):
        resolved = []
        for interaction_key in self.selected_interactions:
            resolved_key = self.dataset.resolve_interaction_key(
                bond_key,
                interaction_key,
            )
            if resolved_key is not None and resolved_key not in resolved:
                resolved.append(resolved_key)
        return resolved

    def _clear_interaction_boxes(self):
        self.interaction_buttons = {}
        self._interaction_button_groups = []
        while self.interaction_selection_layout.count():
            widget = self.interaction_selection_layout.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        while self.interaction_boxes:
            box = self.interaction_boxes.pop()
            self.interaction_layout.removeWidget(box)
            box.hide()
            box.deleteLater()

    def current_bond_key(self):
        index = self.bond_combo.currentIndex()
        if index < 0:
            return None

        return self.bond_combo.itemData(index)

    def selected_interaction_keys(self):
        return [
            box.property("interaction_key")
            for box in self.interaction_boxes
            if box.isChecked()
        ]

    def plot_selected(self, *args):
        if self.updating_checkboxes:
            return

        self.selected_interactions = self.selected_interaction_keys()
        bond_key = self.current_bond_key()
        if bond_key is not None:
            self.selected_by_bond[str(bond_key)] = list(self.selected_interactions)
            self._sync_plotted_selection(
                entry for entry in self.legend_entries if entry.bond_key == str(bond_key)
            )
        self._update_interaction_buttons()
        self._sync_legend_checkboxes()
        self._update_selection_info()

    def clear_selection(self):
        self.updating_checkboxes = True
        for box in self.interaction_boxes:
            box.setChecked(False)
        self.updating_checkboxes = False
        self.selected_interactions = []
        self.selected_by_bond = {}
        self._update_interaction_buttons()
        self._sync_legend_checkboxes()
        self._update_selection_info()

    def _sync_legend_checkboxes(self):
        for entry, boxes in self.legend_checkboxes.items():
            checked = entry.interaction_key in self.selected_by_bond.get(entry.bond_key, [])
            for box in boxes:
                previous = box.blockSignals(True)
                box.setChecked(checked)
                box.blockSignals(previous)

    def _sync_plotted_selection(self, entries):
        """Apply checkbox changes to already-added interactions, as spin pairs."""
        changed = False
        for entry in entries:
            if entry not in self.legend_entries:
                continue
            checked = entry.interaction_key in self.selected_by_bond.get(entry.bond_key, [])
            if checked and entry not in self.plot_entries:
                self.plot_entries.append(entry)
                changed = True
            elif not checked and entry in self.plot_entries:
                self.plot_entries.remove(entry)
                if (self.selected_curve_key is not None
                        and self.selected_curve_key[0] == ("interaction", entry.bond_key, entry.interaction_key)):
                    self.selected_curve_key = None
                changed = True
        if changed:
            # Do not destroy a proxy checkbox while its click event is running.
            self._legend_redraw_timer.start(0)

    def _legend_interaction_toggled(self, entry, checked):
        keys = set(self.selected_by_bond.get(entry.bond_key, []))
        if checked:
            keys.add(entry.interaction_key)
        else:
            keys.discard(entry.interaction_key)
        self.selected_by_bond[entry.bond_key] = [
            key for key in self.dataset.interaction_keys(entry.bond_key) if key in keys
        ]
        self._sync_plotted_selection((entry,))
        if str(self.current_bond_key()) == entry.bond_key:
            self.updating_checkboxes = True
            try:
                for box in self.interaction_boxes:
                    box.setChecked(box.property("interaction_key") in keys)
            finally:
                self.updating_checkboxes = False
            self.selected_interactions = self.selected_interaction_keys()
        self._update_interaction_buttons()
        self._sync_legend_checkboxes()
        self._update_selection_info()

    def selected_plot_entries(self):
        """Collect the retained checkbox selections across all bonds."""
        entries = []
        if self.dataset is None:
            return entries
        for bond_key in self.dataset.bond_keys:
            for key in self.selected_by_bond.get(str(bond_key), []):
                resolved = self.dataset.resolve_interaction_key(bond_key, key)
                if resolved is not None:
                    entry = CohpPlotEntry(str(bond_key), resolved)
                    if entry not in entries:
                        entries.append(entry)
        return entries

    def add_selected_to_plots(self):
        if self.updating_checkboxes:
            return

        if self.dataset is None:
            self.info_label.setText("No COHPCAR data loaded")
            return

        selection_entries = self.selected_plot_entries()

        if not selection_entries:
            self.info_label.setText("No interactions selected")
            return

        added_count = 0
        for entry in selection_entries:
            if entry not in self.legend_entries:
                self.legend_entries.append(entry)
            if entry in self.plot_entries:
                continue
            self.plot_entries.append(entry)
            added_count += 1

        selection = tuple(selection_entries)
        if selection and not any(
            set(selection) == set(existing) for existing in self.selection_sums
        ):
            self.selection_sums.append(selection)

        self.info_label.setText(
            f"Added {added_count} interaction(s). Active plots: {len(self.plot_entries)}"
        )
        self.redraw_active_plots()

    def clear_plots(self):
        self.selected_curve_key = None
        self.plot_entries = []
        self.legend_entries = []
        self.selection_sums = []
        self.redraw_active_plots()
        self._update_selection_info()

    def redraw_active_plots(self):
        self._legend_redraw_timer.stop()
        self._reset_plot_overlays()

        if self.dataset is None:
            self.refresh_structure_highlights()
            self.info_label.setText("No COHPCAR data loaded")
            return

        if not self.legend_entries:
            self.refresh_structure_highlights()
            return

        valid_entries = []
        for entry in self.plot_entries:
            if self.dataset.resolve_interaction_key(
                entry.bond_key,
                entry.interaction_key,
            ) is not None:
                valid_entries.append(entry)

        self.plot_entries = valid_entries
        self.legend_entries = [
            entry for entry in self.legend_entries
            if self.dataset.resolve_interaction_key(entry.bond_key, entry.interaction_key) is not None
        ]
        colors = self._colors_for_count(len(self.legend_entries))

        for index, entry in enumerate(self.legend_entries):
            self._plot_entry(entry, colors[index], visible=entry in valid_entries)

        if self.show_sum_checkbox.isChecked():
            for selection in self.selection_sums:
                active_selection = tuple(entry for entry in selection if entry in valid_entries)
                if not active_selection:
                    continue
                curves = {}
                for entry in selection:
                    if entry not in valid_entries:
                        continue
                    for spin, values in self.dataset.interaction_curves(
                        entry.bond_key, entry.interaction_key
                    ).items():
                        if spin not in curves:
                            curves[spin] = np.array(values, dtype=float, copy=True)
                        else:
                            curves[spin] += values
                self._plot_interaction(
                    curves,
                    self.dataset.selection_label(active_selection),
                    self.SUM_SPIN_UP_COLOR,
                    down_color=self.SUM_SPIN_DOWN_COLOR,
                    linewidth=self.SUM_LINEWIDTH,
                    curve_key=("sum", tuple(selection)),
                )

        if self.show_average_checkbox.isChecked() and valid_entries:
            totals, counts = {}, {}
            for entry in valid_entries:
                for spin, values in self.dataset.interaction_curves(
                    entry.bond_key, entry.interaction_key
                ).items():
                    if spin not in totals:
                        totals[spin] = np.array(values, dtype=float, copy=True)
                        counts[spin] = 1
                    else:
                        totals[spin] += values
                        counts[spin] += 1
            self._plot_interaction(
                {spin: values / counts[spin] for spin, values in totals.items()},
                "Average of plotted interactions",
                self.AVERAGE_SPIN_UP_COLOR,
                down_color=self.AVERAGE_SPIN_DOWN_COLOR,
                linewidth=self.AVERAGE_LINEWIDTH,
                curve_key=("average", tuple(valid_entries)),
            )

        self._update_curve_highlights()
        self.update_bounded_plot_y_range()
        self.refresh_structure_highlights()

    def _connect_structure_signals(self):
        control = self.structure_control
        geometry_signal = getattr(control, "geometry_status_changed", None)
        if geometry_signal is not None:
            geometry_signal.connect(self.refresh_structure_highlights)
        for name in ("geometry_slider", "sphere_radius_slider", "bond_cylinder_radius_spinbox"):
            widget = getattr(control, name, None)
            if widget is not None:
                widget.valueChanged.connect(self.refresh_structure_highlights)

    def refresh_structure_highlights(self, *_args):
        previous_plotter = self._highlight_plotter
        self._clear_structure_highlights(render=False)
        viewer = self.structure_viewer
        if (
            viewer is None or self.dataset is None or not self._highlight_active
            or not self.highlight_bonds_checkbox.isChecked() or not self.plot_entries
        ):
            if previous_plotter is not None:
                previous_plotter.render()
            return

        data = viewer.data
        coordinates = getattr(data, "outcar_coordinates", None)
        if coordinates is not None and len(coordinates):
            slider = getattr(self.structure_control, "geometry_slider", None)
            index = slider.value() if slider is not None else 0
            coordinates = coordinates[max(0, min(index, len(coordinates) - 1))]
        else:
            coordinates = getattr(data, "coordinates", getattr(data, "init_coordinates", None))
        if coordinates is None:
            if previous_plotter is not None:
                previous_plotter.render()
            return
        lattice = getattr(data, "unit_cell_vectors", None)
        if callable(lattice):
            lattice = lattice()
        if lattice is None and getattr(data, "poscar", None) is not None:
            lattice = data.poscar.unit_cell_vectors()

        atom_radius = max(float(getattr(
            self.structure_control, "sphere_radius", getattr(viewer, "sphere_radius", 0.5)
        )) * 1.45, 0.2)
        bond_radius = max(float(getattr(self.structure_control, "bond_cylinder_radius", 0.12)) * 1.6, 0.18)
        atom_points, bonds = {}, {}
        for bond_key in dict.fromkeys(entry.bond_key for entry in self.plot_entries):
            points = self.dataset.bond_points(bond_key, coordinates, lattice)
            if points is None:
                continue
            keys = tuple(tuple(np.round(point, 8)) for point in points)
            atom_points.update(zip(keys, points))
            if keys[0] != keys[1]:
                bonds[tuple(sorted(keys))] = points
        self.structure_highlight_actors = [
            self._create_highlight_sphere(point, atom_radius) for point in atom_points.values()
        ] + [
            self._create_highlight_bond(*points, bond_radius) for points in bonds.values()
        ]
        self._highlight_plotter = viewer.plotter
        for actor in self.structure_highlight_actors:
            viewer.plotter.renderer.AddActor(actor)
        viewer.plotter.render()

    @staticmethod
    def _highlight_actor(source):
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(source.GetOutputPort())
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.PickableOff()
        prop = actor.GetProperty()
        prop.SetColor(0.0, 0.0, 1.0)
        prop.SetSpecular(0.33)
        prop.SetSpecularPower(14)
        prop.SetAmbient(0.37)
        prop.SetDiffuse(0.64)
        prop.SetInterpolationToPhong()
        return actor

    @classmethod
    def _create_highlight_sphere(cls, point, radius):
        from vtkmodules.vtkFiltersSources import vtkSphereSource

        sphere = vtkSphereSource()
        sphere.SetCenter(*point)
        sphere.SetRadius(radius)
        sphere.SetThetaResolution(32)
        sphere.SetPhiResolution(32)
        return cls._highlight_actor(sphere)

    @classmethod
    def _create_highlight_bond(cls, point1, point2, radius):
        from vtkmodules.vtkFiltersCore import vtkTubeFilter
        from vtkmodules.vtkFiltersSources import vtkLineSource

        line = vtkLineSource()
        line.SetPoint1(*point1)
        line.SetPoint2(*point2)
        tube = vtkTubeFilter()
        tube.SetInputConnection(line.GetOutputPort())
        tube.SetRadius(radius)
        tube.SetNumberOfSides(24)
        tube.CappingOn()
        return cls._highlight_actor(tube)

    def _clear_structure_highlights(self, render=True):
        plotter = self._highlight_plotter
        if plotter is not None:
            for actor in self.structure_highlight_actors:
                plotter.renderer.RemoveActor(actor)
            if render:
                plotter.render()
        self.structure_highlight_actors = []
        self._highlight_plotter = None

    def showEvent(self, event):
        super().showEvent(event)
        self._highlight_active = True
        self.refresh_structure_highlights()

    def closeEvent(self, event):
        self._highlight_active = False
        self._clear_structure_highlights()
        super().closeEvent(event)

    def _plot_entry(self, entry, color, visible=True):
        curves = self.dataset.interaction_curves(
            entry.bond_key,
            entry.interaction_key,
        )
        label = self._plot_entry_label(entry)
        self._plot_interaction(curves, label, color,
                               curve_key=("interaction", entry.bond_key, entry.interaction_key),
                               visible=visible)

    def _plot_interaction(self, curves, label, color, down_color=None, linewidth=None, curve_key=None, visible=True):
        mode = self.spin_combo.currentData()
        visible_spins = {Spin.up, Spin.down} if mode == "both" else {Spin.up if mode == "up" else Spin.down}
        up_color = QtGui.QColor(color)
        if down_color is None:
            down_color = QtGui.QColor(color)
            down_color.setAlpha(self.SPIN_DOWN_ALPHA)
        else:
            down_color = QtGui.QColor(down_color)

        spin_specs = [
            (Spin.up, up_color),
            (Spin.down, down_color),
        ]

        plotted_items = [{}, {}]
        curve_key = curve_key if curve_key is not None else ("label", label)
        for spin, spin_color in spin_specs:
            if spin not in curves or spin not in visible_spins:
                continue

            pen = pg.mkPen(
                spin_color,
                width=self.PLOT_LINEWIDTH if linewidth is None else linewidth,
            )
            pen.setCapStyle(QtCore.Qt.RoundCap)
            pen.setJoinStyle(QtCore.Qt.RoundJoin)

            for plot_widget, items in zip(
                (self.full_range_plot, self.bounded_plot), plotted_items
            ):
                item = pg.PlotDataItem(
                    np.asarray(curves[spin]),
                    self.dataset.energies,
                    pen=pen,
                )
                tag_curve(item, label.split(" | ", 1)[0], "alpha" if spin == Spin.up else "beta")
                item.cohp_curve_key = (curve_key, spin)
                item.cohp_base_pen = QtGui.QPen(pen)
                item.cohp_base_z = item.zValue()
                item.cohp_highlighted = False
                item.setCurveClickable(True, width=12)
                item.curve.setCursor(QtCore.Qt.PointingHandCursor)
                item.sigClicked.connect(self._plot_curve_clicked)
                if visible:
                    plot_widget.addItem(item)
                    self._plotted_curve_items.append(item)
                else:
                    item.hide()
                items[spin] = item
        for legend, items in zip(self.plot_legends, plotted_items):
            if items:
                legend_label = " | ".join(
                    part for part in label.split(" | ")
                    if not ("ICOHP ↑:" in part and Spin.up not in visible_spins)
                    and not ("ICOHP ↓:" in part and Spin.down not in visible_spins)
                )
                display_label = escape(legend_label)
                if label.startswith("Sum "):
                    display_label = display_label.replace("; ", ";<br>")
                for prefix in ("ICOHP", "Sum ICOHP"):
                    display_label = display_label.replace(f" | {prefix} ↑:", f"<br>{prefix} ↑:")
                    separator = "; " if f"{prefix} ↑:" in legend_label else "<br>"
                    display_label = display_label.replace(f" | {prefix} ↓:", f"{separator}{prefix} ↓:")
                if curve_key[0] == "interaction":
                    entry = CohpPlotEntry(curve_key[1], curve_key[2])
                    box = QtWidgets.QCheckBox()
                    box.setStyleSheet(self.styleSheet())
                    box.setChecked(entry.interaction_key in self.selected_by_bond.get(entry.bond_key, []))
                    box.setToolTip("Select/deselect this interaction and both spin channels")
                    box.toggled.connect(lambda checked, target=entry: self._legend_interaction_toggled(target, checked))
                    self.legend_checkboxes.setdefault(entry, []).append(box)
                    sample = InteractionLegendSample(items, box)
                else:
                    sample = SpinPairSample(items)
                legend.addItem(sample, display_label)
                sample, legend_text = legend.items[-1]
                legend_text.sigClicked.connect(lambda target=curve_key: self._legend_name_clicked(target))
                legend_text.cohp_highlighted = False
                legend_text.setToolTip(legend_label)
                self._legend_curve_items.append((sample, legend_text, dict(legend_text.opts), items))

    def _plot_curve_clicked(self, item, event):
        if event is not None and event.button() != QtCore.Qt.LeftButton:
            return
        if event is not None and hasattr(event, "scenePos"):
            item = self._nearest_plot_curve(item, event.scenePos())
        key = item.cohp_curve_key
        self.selected_curve_key = None if self.selected_curve_key == key else key
        self._update_curve_highlights()

    def _legend_name_clicked(self, curve_key):
        if not any(item.cohp_curve_key[0] == curve_key and item.isVisible()
                   for item in self._plotted_curve_items):
            return
        key = (curve_key, None)  # A shared legend name represents both spin channels.
        self.selected_curve_key = None if self.selected_curve_key == key else key
        self._update_curve_highlights()

    def _curve_is_highlighted(self, key):
        return self.selected_curve_key == key or self.selected_curve_key == (key[0], None)

    def _nearest_plot_curve(self, clicked_item, position):
        """Resolve overlapping click margins by distance in screen coordinates."""
        nearest, best_distance = clicked_item, float("inf")
        for item in self._plotted_curve_items:
            if not item.isVisible() or item.getViewBox() is not clicked_item.getViewBox():
                continue
            x, y = item.getData()
            if x is None or y is None or len(x) < 2:
                continue
            transform = item.sceneTransform()
            screen_x = transform.m11() * x + transform.m21() * y + transform.dx()
            screen_y = transform.m12() * x + transform.m22() * y + transform.dy()
            dx, dy = np.diff(screen_x), np.diff(screen_y)
            px, py = position.x() - screen_x[:-1], position.y() - screen_y[:-1]
            lengths = dx * dx + dy * dy
            fraction = np.clip(np.divide(px * dx + py * dy, lengths,
                                         out=np.zeros_like(lengths), where=lengths > 0), 0, 1)
            distances = (px - fraction * dx) ** 2 + (py - fraction * dy) ** 2
            finite = distances[np.isfinite(distances)]
            if finite.size and finite.min() < best_distance:
                best_distance = finite.min()
                nearest = item
        return nearest

    def _update_curve_highlights(self):
        for item in self._plotted_curve_items:
            selected = self._curve_is_highlighted(item.cohp_curve_key)
            if selected == item.cohp_highlighted:
                continue
            item.cohp_highlighted = selected
            pen = QtGui.QPen(item.cohp_base_pen)
            if selected:
                pen.setWidthF(pen.widthF() + 1.8)
                color = pen.color()
                color.setAlpha(255)
                pen.setColor(color)
            item.setPen(pen)
            item.setShadowPen(pg.mkPen("#ffd166", width=pen.widthF() + 3) if selected else None)
            item.setZValue(item.cohp_base_z + 100 if selected else item.cohp_base_z)
        for sample, label, options, items in self._legend_curve_items:
            selected = any(self._curve_is_highlighted(item.cohp_curve_key) for item in items.values())
            if selected == label.cohp_highlighted:
                if selected:
                    sample.update()
                continue
            label.cohp_highlighted = selected
            style = dict(options)
            if selected:
                style.update(color="#ffd166", bold=True)
            label.setText(label.text, **style)
            sample.update()

    def _plot_entry_label(self, entry):
        icohp_label = self.dataset.icohp_label([entry])
        sites = self.dataset.interaction_sites(entry.bond_key, entry.interaction_key)
        if sites is not None:
            label = " ↔ ".join(
                f"{atom} {orbital or ''}".rstrip() for atom, orbital in sites
            )
            return label + (" (total)" if entry.interaction_key == TOTAL_INTERACTION_KEY else "") + icohp_label
        interaction_label = self.dataset.interaction_label(
            entry.bond_key,
            entry.interaction_key,
        )
        return interaction_label + icohp_label

    def _reset_plot_overlays(self):
        self.legend_checkboxes = {}
        self._plotted_curve_items = []
        self._legend_curve_items = []
        self._clear_plot_widget(self.full_range_plot)
        self._clear_plot_widget(self.bounded_plot)
        self._create_region()
        self._add_reference_lines()
        self._create_legends()

    def _clear_plot_widget(self, plot_widget):
        plot_widget.getPlotItem().clear()

    def _create_region(self):
        self.region = pg.LinearRegionItem(
            values=self.current_region,
            orientation=pg.LinearRegionItem.Horizontal,
            pen=pg.mkPen("#8bd3ec", width=1.3),
            brush=pg.mkBrush(95, 179, 214, 45),
        )
        self.region.setHoverBrush(pg.mkBrush(95, 179, 214, 80))
        self.full_range_plot.addItem(self.region)
        self.region.sigRegionChanged.connect(self.update_bounded_plot_y_range)

    def _create_legends(self):
        for legend in self.plot_legends:
            legend.clear()
            if legend.scene() is not None:
                legend.scene().removeItem(legend)
        title = {"both": "Spin ↑ / ↓ (top / bottom)", "up": "Spin up ↑", "down": "Spin down ↓"}[
            self.spin_combo.currentData()
        ]
        self.plot_legends = [
            self._make_legend(plot_widget, (10, 10), title)
            for plot_widget in (self.full_range_plot, self.bounded_plot)
        ]

    def _make_legend(self, plot_widget, offset, title):
        legend = CohpLegendItem(offset=offset, labelTextColor=self.AXIS_COLOR)
        legend.layout.setColumnMinimumWidth(0, SpinPairSample.SAMPLE_WIDTH)
        legend.layout.setColumnMaximumWidth(0, SpinPairSample.SAMPLE_WIDTH)
        legend.layout.setHorizontalSpacing(8)
        legend.setParentItem(plot_widget.getPlotItem())
        legend.setBrush(pg.mkBrush(17, 22, 28, 230))
        legend.setPen(pg.mkPen("#405064"))
        dummy = pg.PlotDataItem([], [], pen=pg.mkPen((0, 0, 0, 0)))
        legend.addItem(dummy, title)
        return legend

    def update_bounded_plot_y_range(self):
        if self.region is None or self.updating_region:
            return

        self.updating_region = True
        min_y, max_y = sorted(self.region.getRegion())
        self.current_region = (float(min_y), float(max_y))
        self.bounded_plot.setYRange(min_y, max_y, padding=0)
        self.updating_region = False

    def update_region_from_bounded_plot(self, *args):
        if self.region is None or self.updating_region:
            return

        self.updating_region = True
        y_range = self.bounded_plot.viewRange()[1]
        self.current_region = (float(y_range[0]), float(y_range[1]))
        self.region.setRegion(y_range)
        self.updating_region = False

    def _update_selection_info(self):
        if self.dataset is None:
            self.info_label.setText("No COHPCAR data loaded")
            return

        bond_key = self.current_bond_key()
        selected_count = len(self.selected_interaction_keys())
        total_selected = len(self.selected_plot_entries())
        active_count = len(self.plot_entries)
        if bond_key is None:
            self.info_label.setText(f"Active plots: {active_count}")
            return

        self.info_label.setText(
            f"{self.dataset.bond_display_label(bond_key)}    "
            f"Selected on this bond: {selected_count}    "
            f"Selected across all bonds: {total_selected}    Active plots: {active_count}"
        )

    def _colors_for_count(self, count):
        if count <= 0:
            return []

        positions = np.array([0.0]) if count == 1 else np.linspace(0.0, 1.0, count)
        color_source = self.color_combo.currentData()

        if color_source == CLASSIC_DOS_COLORS_ID:
            return self._classic_colors(positions)

        try:
            color_map = pg.colormap.get(color_source)
            return color_map.map(positions, mode="qcolor")
        except Exception:
            return self._classic_colors(positions)

    @staticmethod
    def _classic_colors(positions):
        colors = []
        last_index = len(CLASSIC_DOS_COLORS) - 1

        for position in positions:
            color_index = int(round(float(position) * last_index))
            colors.append(QtGui.QColor(CLASSIC_DOS_COLORS[color_index]))

        return colors

    def _add_reference_lines(self):
        fermi_pen = pg.mkPen("#5fb3d6", width=1.2, style=QtCore.Qt.DashLine)
        zero_pen = pg.mkPen("#405064", width=1.0, style=QtCore.Qt.DotLine)

        for plot_widget in (self.full_range_plot, self.bounded_plot):
            plot_widget.addItem(
                pg.InfiniteLine(
                    pos=0.0,
                    angle=0,
                    pen=fermi_pen,
                    movable=False,
                )
            )
            plot_widget.addItem(
                pg.InfiniteLine(
                    pos=0.0,
                    angle=90,
                    pen=zero_pen,
                    movable=False,
                )
            )


COHPCAR_VIEWER_STYLESHEET = """
QMainWindow#cohpcarViewer, QWidget#cohpcarCentral {
    background-color: #11161c;
    color: #dce5ee;
}

QWidget#cohpcarSidePanel, QWidget#cohpcarInteractionList {
    background-color: #151a21;
}

QLabel {
    color: #dce5ee;
    background: transparent;
}

QPushButton {
    color: #edf4fa;
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #2f3b4a, stop:1 #202833);
    border: 1px solid #405064;
    border-radius: 6px;
    padding: 4px 9px;
    min-height: 18px;
}

QPushButton:hover {
    background-color: #2b3948;
    border-color: #5fb3d6;
}

QPushButton:pressed {
    background-color: #11161c;
    border-color: #d4a84f;
}

QPushButton:checked {
    background-color: #2f7fa5;
    border-color: #8bd3ec;
}

QGroupBox {
    color: #dce5ee;
    border: 1px solid #334050;
    border-radius: 6px;
    margin-top: 9px;
    padding-top: 9px;
}

QComboBox {
    color: #edf4fa;
    background-color: #0f141a;
    border: 1px solid #334050;
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: #2f7fa5;
}

QComboBox:focus {
    border-color: #5fb3d6;
}

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QScrollArea {
    background-color: #151a21;
    border: 1px solid #27313d;
    border-radius: 6px;
}

QCheckBox {
    spacing: 7px;
    color: #dce5ee;
    background: transparent;
    padding: 3px 2px;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border: 1px solid #536272;
    background-color: #10161d;
    border-radius: 4px;
}

QCheckBox::indicator:checked {
    background-color: #5fb3d6;
    border-color: #8bd3ec;
}

QSplitter::handle {
    background-color: #27313d;
}

QSplitter::handle:hover {
    background-color: #5fb3d6;
}
"""


def get_initial_cohpcar_filename(default_dir=None):
    directory = Path(default_dir or Path.cwd())
    filename = directory / LOCAL_COHPCAR_FILENAME
    if filename.is_file():
        return str(filename)
    return None


def open_cohpcar_window(
    default_dir=None,
    parent=None,
    selected_bond_key=None,
    selected_interactions=None,
    structure_viewer=None,
    structure_control=None,
):
    window = CohpcarPlotWindow(
        default_dir=default_dir,
        parent=parent,
        selected_bond_key=selected_bond_key,
        selected_interactions=selected_interactions,
        structure_viewer=structure_viewer,
        structure_control=structure_control,
    )
    filename = get_initial_cohpcar_filename(default_dir)

    if filename is not None:
        window.load_file(
            filename,
            selected_bond_key=selected_bond_key,
            selected_interactions=selected_interactions,
        )

    return window


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = open_cohpcar_window(default_dir=os.getcwd())
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
