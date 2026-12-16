import time
import vtk

tic = time.perf_counter()
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QApplication, QLabel, \
    QFileDialog, QPushButton, QHBoxLayout, QSlider, QMainWindow, QProgressBar, QDialog, QMessageBox, \
    QGroupBox, QSpacerItem, QSizePolicy, QGridLayout, QCheckBox, QSpinBox
from PyQt5 import QtCore
import numpy as np
import subprocess, tempfile
from process_CHGCAR import CHGCARParser
try:
    from memory_profiler import profile
except ImportError:
    pass
import sys
import os
from bader import BaderParser
from lobster.charge import LobsterChargeParser
from ddec_bond_orders import DDECBondOrders, parse_atom_ranges
toc = time.perf_counter()
print(f'importing in chgcar, time: {toc - tic:0.4f} seconds')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'third_party'))

class DialogWIndow(QDialog):
    """
    This class provides a window which is shown when heavy I/O operations
    are done, e.g. reading CHGCAR file
    """
    def __init__(self, file_path):
        """ Initialize """
        super().__init__()
        self.setModal(True)
        layout = QVBoxLayout()
        #self.setMinimumSize(300,300)
        self.header = QLabel("processing CHGCAR file...")
        self.file_size = os.path.getsize(file_path) / 1024 / 1024
        self.size_label = QLabel(f"The size of a file is {self.file_size: .2f}  MB")
        self.timing_label = QLabel(f"Reading will take approx. {self.estimate_timing(self.file_size):.1f} seconds")
        self.label1 = QLabel('processing CHGCAR file...')
        layout.addWidget(self.header)
        layout.addWidget(self.size_label)
        layout.addWidget(self.timing_label)
        layout.addWidget(self.label1)

        self.progressBar = QProgressBar()
        self.progressBar.setRange(0,100)
        self.progressBar.setValue(0)
        self.progressBar.setAlignment(QtCore.Qt.AlignCenter)

        layout.addWidget(self.progressBar)
        self.setLayout(layout)

    def estimate_timing(self, size):
        time = 1.1451 + 0.0222803*size
        return time
    def update_progress(self, value):
        self.progressBar.setValue(value)

    def change_label(self, text):
        self.label1.setText(text)

class ChgcarVis(QWidget):
    """ this class provides functionality for reading, displaying and
    controlling the electron charge density plots.

    Parameters
    ----------------------
    plotter : class
        structure control widget plotter from structure plot

    """
    load_data = QtCore.pyqtSignal(str)
    def __init__(self,structure_variable_control):
        """ Initialize """
        super().__init__()
        self.structure_variable_control = structure_variable_control
        self.chg_plotter = self.structure_variable_control.structure_control_widget.plotter
        self.contour_type = 'total'
        self.chg_button_counter = 0
        self.current_contour_actor = None
        self.box_widget = None
        self.supercell_made = None
        self.charge_data = None
        self.chg_threads = []
        self.chg_file_paths = []
        self.chgcar_data = {}
        self.structure_variable_control.atom_deleted.connect(self.delete_atom)
        self.structure_variable_control.all_atoms_deleted.connect(self.create_header_when_deleted)

        self.initUI()

    def initUI(self):
        self.layout = QVBoxLayout(self)
        self.layout.setAlignment(QtCore.Qt.AlignTop)
        self.init_chgcar_UI()
        spacer = QSpacerItem(20,40,QSizePolicy.Minimum, QSizePolicy.Minimum)
        self.layout.addSpacerItem(spacer)
        self.init_bader_UI()
        self.init_DDEC_UI()
        self.init_volumetric_edit_UI()
        self.init_averaging_UI()

    def init_chgcar_UI(self):
        """ initialize GUI for this tab """

        self.chgcar_frame = QGroupBox(self)
        self.chgcar_frame.setTitle("CHGCAR manipulation")
        self.chgcar_frame.setMinimumHeight(230)

        self.chgcar_frame_layout = QVBoxLayout(self.chgcar_frame)
        self.chgcar_frame_layout.setAlignment(QtCore.Qt.AlignTop)
        self.chgcar_frame_layout.setSpacing(8)

        # create buttons
        self.chg_file_button = QPushButton('open CHGCAR')
        self.chg_file_button.clicked.connect(self.select_chg_file)
        self.chgcar_frame_layout.addWidget(self.chg_file_button)

        self.spin_buttons = {
            "total": QPushButton('Total'),
            "spin": QPushButton('Spin'),
            "alfa": QPushButton('Alfa'),
            "beta": QPushButton('Beta'),
            "clear": QPushButton('Clear')
        }
        spin_layout = QHBoxLayout()
        spin_layout.setSpacing(6)
        for spin_type, btn in self.spin_buttons.items():
            btn.setMinimumWidth(5)
            spin_layout.addWidget(btn)
            btn.clicked.connect(lambda _, t=spin_type: self.set_spin_type(t))
            if spin_type != "clear":
                btn.clicked.connect(self.add_contours)
            else:
                btn.clicked.connect(self.clear_contours)
        self.chgcar_frame_layout.addLayout(spin_layout)

         # layout for isosurface value slider
        self.eps_layout = QHBoxLayout()
        self.eps_layout.setSpacing(8)
        self.chg_eps_text = QLabel("isosurface value (eps) :")
        self.chg_eps_value_label = QLabel()

        self.chg_eps_slider = QSlider()
        self.chg_eps_slider.setOrientation(QtCore.Qt.Horizontal)
        self.chg_eps_slider.setMinimum(0)
        self.chg_eps_slider.setMaximum(100)
        self.chg_eps_slider.setValue(10)
        self.chg_eps_slider.setTickInterval(1)
        self.chg_eps_slider.setSingleStep(1)
        self.eps = self.chg_eps_slider.value()/100

        self.chg_eps_value_label.setText(str(self.eps))

        self.chg_eps_slider.sliderReleased.connect(self.update_eps)
        self.chg_eps_slider.sliderReleased.connect(self.add_contours)
        self.chg_eps_slider.valueChanged.connect(self.change_eps_label)

        self.eps_layout.addWidget(self.chg_eps_text)
        self.eps_layout.addWidget(self.chg_eps_value_label)
        self.eps_layout.addWidget(self.chg_eps_slider)

        self.manipulate_charge_layout = QGridLayout()
        self.manipulate_charge_layout.setHorizontalSpacing(8)
        self.manipulate_charge_layout.setVerticalSpacing(8)
        self.add_box_button = QPushButton('Add box')
        self.add_box_button.clicked.connect(self.add_flip_box_widget)

        self.remove_box_button = QPushButton('Remove box')
        self.remove_box_button.clicked.connect(self.remove_flip_box_widget)

        self.flip_spin_button = QPushButton('Flip spin density')
        self.flip_spin_button.clicked.connect(self.flip_spin_density)

        self.remove_density_button = QPushButton('Remove density')
        self.remove_density_button.clicked.connect(self.remove_density)

        self.make_supercell_button = QPushButton('Make supercell')
        self.make_supercell_button.clicked.connect(self.make_supercell)

        save_chgcar_button = QPushButton('Save CHGCAR')
        save_chgcar_button.clicked.connect(self.write_chgcar)

        chg_btns = [self.add_box_button, self.remove_box_button, self.flip_spin_button,self.remove_density_button, self.make_supercell_button]
        for btn in chg_btns:
            btn.setMinimumWidth(5)

        self.manipulate_charge_layout.addWidget(self.add_box_button,0,0)
        self.manipulate_charge_layout.addWidget(self.remove_box_button,0,1)
        self.manipulate_charge_layout.addWidget(self.flip_spin_button,1,0)
        self.manipulate_charge_layout.addWidget(self.remove_density_button,1,1)
        self.manipulate_charge_layout.addWidget(self.make_supercell_button,2,0)
        self.manipulate_charge_layout.addWidget(save_chgcar_button,2,1)

        self.chgcar_frame_layout.addLayout(self.eps_layout)
        self.chgcar_frame_layout.addLayout(self.manipulate_charge_layout)
        self.layout.addWidget(self.chgcar_frame)

    def init_bader_UI(self):
        self.bader_file = None
        self.bader_data_loaded = False
        self.charge_file = None
        self.lobster_charges = None
        self.bader_charges_actor = None
        self.lobster_charges_actor = None
        self.bader_frame = QGroupBox(self)
        self.bader_frame.setTitle("Atomic charge manipulation")
        self.bader_frame.setMinimumHeight(155)
        self.bader_frame_layout = QVBoxLayout(self.bader_frame)
        self.bader_frame_layout.setAlignment(QtCore.Qt.AlignTop)

        open_file_button = QPushButton("Open charge file")
        open_file_button.clicked.connect(self.open_charge_file)
        self.bader_frame_layout.addWidget(open_file_button)

        print_button = QPushButton("Print sum of selection")
        print_button.setToolTip("For LOBSTER, print the checked charge types, or both if neither is checked.")
        print_button.clicked.connect(self.print_charge_sum)
        self.bader_frame_layout.addWidget(print_button)

        print_separate_button = QPushButton("Print separate selection")
        print_separate_button.setToolTip(print_button.toolTip())
        print_separate_button.clicked.connect(self.print_separate_charges)
        self.bader_frame_layout.addWidget(print_separate_button)

        self.charges_button_cb = QCheckBox()
        self.charges_button_cb.setChecked(False)
        self.charges_button_cb.setText("show bader charges")

        self.charges_button_cb.stateChanged.connect(self.show_charge_labels)
        self.bader_frame_layout.addWidget(self.charges_button_cb)

        self.mulliken_charges_cb = QCheckBox("Show Mulliken charges")
        self.loewdin_charges_cb = QCheckBox("Show Löwdin charges")
        for checkbox in (self.mulliken_charges_cb, self.loewdin_charges_cb):
            checkbox.setVisible(False)
            checkbox.stateChanged.connect(self.show_charge_labels)
            self.bader_frame_layout.addWidget(checkbox)

        self.structure_variable_control.structure_control_widget.cutoff_planes_changed.connect(
            self.show_charge_labels)

        self.layout.addWidget(self.bader_frame)

    def init_DDEC_UI(self):
        self.DDEC_file = None
        self.ddec_bond_orders = None
        self.ddec_bond_orders_actor = None
        self.ddec_atom_count = None
        self.ddec_frag1_atoms = []
        self.ddec_frag2_atoms = []
        self.ddec_window = None

        self.ddec_frame = QGroupBox(self)
        self.ddec_frame.setTitle("Bond order manipulation")
        self.ddec_frame_layout = QVBoxLayout(self.ddec_frame)
        self.ddec_frame_layout.setAlignment(QtCore.Qt.AlignTop)

        self.DDEC_open_file_btn = QPushButton("Open DDEC bond-order file")
        self.DDEC_open_file_btn.clicked.connect(self.open_ddec_bond_order_file)
        self.ddec_frame_layout.addWidget(self.DDEC_open_file_btn)
        self.DDEC_file_label = QLabel("No bond-order file selected")
        self.DDEC_file_label.setWordWrap(True)
        self.ddec_frame_layout.addWidget(self.DDEC_file_label)
        self.DDEC_bond_orders_cb = QCheckBox("Show bond orders")
        self.DDEC_bond_orders_cb.setVisible(False)
        self.DDEC_bond_orders_cb.toggled.connect(self.show_ddec_bond_orders)
        self.ddec_frame_layout.addWidget(self.DDEC_bond_orders_cb)
        self.DDEC_choose_window_btn = QPushButton("Choose DDEC fragments")
        self.DDEC_choose_window_btn.clicked.connect(self.perform_BO)
        self.ddec_frame_layout.addWidget(self.DDEC_choose_window_btn)
        self.DDEC_summary_label = QLabel("All atom pairs")
        self.DDEC_summary_label.setWordWrap(True)
        self.ddec_frame_layout.addWidget(self.DDEC_summary_label)

        self.structure_variable_control.structure_changed.connect(self.show_ddec_bond_orders)
        self.structure_variable_control.atom_selection_changed.connect(self.show_ddec_bond_orders)
        self.structure_variable_control.structure_control_widget.cutoff_planes_changed.connect(
            self.show_ddec_bond_orders)
        self.structure_variable_control.atom_deleted.connect(self.clear_ddec_data)

        self.layout.addWidget(self.ddec_frame)

    def open_ddec_bond_order_file(self):
        directory = os.path.dirname(getattr(self, "chg_file_path", "")) or os.getcwd()
        initial_path = self.DDEC_file or os.path.join(directory, "DDEC6_even_tempered_bond_orders.cleaned")
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open DDEC bond orders", initial_path,
            "DDEC bond orders (*.cleaned *.csv);;All files (*)")
        if file_path:
            try:
                self.process_ddec_bond_order_file(file_path)
            except (OSError, ValueError, UnicodeError) as error:
                QMessageBox.warning(self, "Cannot open DDEC bond orders", str(error))

    def process_ddec_bond_order_file(self, file_path):
        orders = DDECBondOrders.read(file_path)
        data = self.structure_variable_control.structure_control_widget.structure_plot_widget.data
        orders.validate_structure(data.stripped_symbols)
        # Replace the current data only after the new file has been validated.
        self.clear_ddec_bond_order_labels()
        self.ddec_bond_orders = orders
        self.ddec_atom_count = len(data.stripped_symbols)
        self.DDEC_file = os.fspath(file_path)
        self.DDEC_file_label.setText(os.path.basename(self.DDEC_file))
        self.DDEC_file_label.setToolTip(self.DDEC_file)
        self.DDEC_bond_orders_cb.setVisible(True)
        self.show_ddec_bond_orders()

    def clear_ddec_bond_order_labels(self):
        if self.ddec_bond_orders_actor is not None:
            self.chg_plotter.remove_actor(self.ddec_bond_orders_actor)
            self.ddec_bond_orders_actor = None

    def clear_ddec_data(self, *_):
        self.clear_ddec_bond_order_labels()
        self.DDEC_file = None
        self.ddec_bond_orders = None
        self.ddec_atom_count = None
        self.ddec_frag1_atoms = []
        self.ddec_frag2_atoms = []
        self.DDEC_bond_orders_cb.setChecked(False)
        self.DDEC_bond_orders_cb.setVisible(False)
        self.DDEC_file_label.setText("No bond-order file selected")
        self.DDEC_file_label.setToolTip("")
        self.update_ddec_summary()
        if self.ddec_window is not None:
            self.ddec_window.close()
            self.ddec_window.set_fragments([], [])

    def filtered_ddec_bond_orders(self):
        control = self.structure_variable_control.structure_control_widget
        indices, _ = control.find_indices_between_planes(use_selection=False)
        allowed = set(indices)
        selected = self.structure_variable_control.get_selected_rows()
        if selected:
            allowed.intersection_update(selected)
        bonds = self.ddec_bond_orders.between_fragments(self.ddec_frag1_atoms, self.ddec_frag2_atoms)
        return [bond for bond in bonds
                if bond.atom1 - 1 in allowed and bond.atom2 - 1 in allowed]

    def update_ddec_summary(self, bonds=None):
        if self.ddec_frag1_atoms:
            frag1 = DDECAtomSelector.format_atoms(self.ddec_frag1_atoms)
            frag2 = DDECAtomSelector.format_atoms(self.ddec_frag2_atoms) if self.ddec_frag2_atoms else "all other atoms"
            text = f"Fragment 1: {frag1}\nFragment 2: {frag2}"
        else:
            text = "All atom pairs"
        if self.ddec_bond_orders is not None:
            if bonds is None:
                bonds = self.filtered_ddec_bond_orders()
            text += f"\n{len(bonds)} pairs; bond-order sum: {sum(bond.value for bond in bonds):.6f}"
        self.DDEC_summary_label.setText(text)
        self.DDEC_summary_label.setMinimumHeight(self.DDEC_summary_label.sizeHint().height())

    def show_ddec_bond_orders(self, *_):
        self.clear_ddec_bond_order_labels()
        if self.ddec_bond_orders is None:
            return
        control = self.structure_variable_control.structure_control_widget
        coordinates = np.asarray(control.structure_plot_widget.data.outcar_coordinates[
            control.geometry_slider.value()], dtype=float)
        if len(coordinates) != self.ddec_atom_count:
            self.clear_ddec_data()
            return
        bonds = self.filtered_ddec_bond_orders()
        self.update_ddec_summary(bonds)
        if not self.DDEC_bond_orders_cb.isChecked():
            return
        if not bonds:
            return
        midpoints = [(coordinates[bond.atom1 - 1] + coordinates[bond.atom2 - 1]) / 2 for bond in bonds]
        self.ddec_bond_orders_actor = self.chg_plotter.add_point_labels(
            np.asarray(midpoints), [f"{bond.value:.4f}" for bond in bonds], font_size=18,
            show_points=False, always_visible=True, shape=None, name="ddec_bond_orders")

    def init_volumetric_edit_UI(self):
        self.volumetric_edit_data = []
        self.vol_edit_frame = QGroupBox(self)
        self.vol_edit_frame.setTitle("Volumetric data editing")
        self.vol_edit_frame.setMinimumHeight(80)
        self.vol_edit_frame_layout = QVBoxLayout(self.vol_edit_frame)

        self.vol_edit_window_btn = QPushButton("Choose Volumetric editing data")
        self.vol_edit_window_btn.clicked.connect(self.edit_volumetric_data)
        self.vol_edit_frame_layout.addWidget(self.vol_edit_window_btn)

        self.layout.addWidget(self.vol_edit_frame)

    def init_averaging_UI(self):
        self.averaging_frame = QGroupBox(self)
        self.averaging_frame.setTitle("Averaging")
        self.averaging_frame.setMinimumHeight(80)
        self.averaging_frame_layout = QVBoxLayout(self.averaging_frame)

        self.averaging_btn = QPushButton("Perform plane or axis averaging")
        self.averaging_btn.clicked.connect(self.perform_averaging)
        self.averaging_frame_layout.addWidget(self.averaging_btn)

        self.averaging_frame_layout.setAlignment(QtCore.Qt.AlignTop)
        self.layout.addWidget(self.averaging_frame)

    def open_bader_file(self):
        self.open_charge_file()

    def open_charge_file(self):
        directory = os.path.dirname(getattr(self, "chg_file_path", "")) or os.getcwd()
        initial_path = self.charge_file or directory
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open charge file", initial_path,
            "Charge files (ACF* CHARGE.lobster);;All files (*)")
        if file_path:
            try:
                self.process_charge_file(file_path)
            except (OSError, ValueError, IndexError) as error:
                QMessageBox.warning(self, "Cannot open charge file", str(error))

    def process_charge_file(self, file_path):
        """Detect the charge format from its contents, including renamed files."""
        with open(file_path, encoding="utf-8-sig") as stream:
            header = stream.read(4096).upper()
        if "MULLIKEN" in header and any(name in header for name in ("LOEWDIN", "LÖWDIN")):
            self.process_lobster_charge_file(file_path)
        elif {"X", "Y", "Z", "CHARGE"}.issubset(header.split()):
            self.process_bader_file(file_path)
        else:
            raise ValueError("Choose a Bader ACF.dat-corrected or LOBSTER CHARGE.lobster file.")

    def process_lobster_charge_file(self, file_path):
        charges = LobsterChargeParser()
        charges.parse(file_path)
        symbols = self.structure_variable_control.structure_control_widget.structure_plot_widget.data.stripped_symbols
        if list(symbols) != charges.symbols:
            raise ValueError("LOBSTER atom numbers/elements do not match the current structure.")

        self.clear_charge_labels()
        self.lobster_charges = charges
        self.bader_data_loaded = False
        self.bader_file = None
        self.charge_file = file_path
        self.charges_button_cb.setVisible(False)
        self.mulliken_charges_cb.setVisible(True)
        self.loewdin_charges_cb.setVisible(True)
        self.show_charge_labels()

    def clear_charge_labels(self):
        for attribute in ("bader_charges_actor", "lobster_charges_actor"):
            actor = getattr(self, attribute, None)
            if actor is not None:
                self.chg_plotter.remove_actor(actor)
                setattr(self, attribute, None)

    def process_bader_file(self, file_path):
        """
        Process Bader charge file
        """
        bader = BaderParser()
        bader.parse(file_path)

        # sanity check
        symb = [item[-1] for item in bader.atoms]
        num = [item[0] for item in bader.atoms]
        symb_and_num = [a+b for a, b, in zip(symb, num)]

        symbols = self.structure_variable_control.structure_control_widget.structure_plot_widget.data.stripped_symbols
        symbols_and_numbers = []
        for i, symbol in enumerate(symbols):
            symbols_and_numbers.append(symbol + str(i+1))

        if symbols_and_numbers != symb_and_num:
            print('oopsie, bader elements doesnt match this structure. Choose other bader file')

        coords = self.structure_variable_control.structure_control_widget.structure_plot_widget.data.outcar_coordinates[-1]
        x = [item[1] for item in bader.atoms]
        y = [item[2] for item in bader.atoms]
        z = [item[3] for item in bader.atoms]
        coords_bader = [[float(x_), float(y_), float(z_)] for x_, y_, z_, in zip(x, y, z)]

        matches = []
        threshold = 0.1
        lst = ['X', 'Y', 'Z']
        for i, (sub1, sub2) in enumerate(zip(coords, coords_bader)):
            for j, (a, b) in enumerate(zip(sub1, sub2)):
                diff = abs(a-b)
                match = diff <= threshold
                matches.append(match)
                if not match:
                    atom = symb_and_num[i]
                    print(f"Element {atom} at coordinate {lst[j]}: "
                    f"{a:.2f} vs {b:.2f} does not match!")

        if not all(matches):
            reply = QMessageBox.question(self, 'Proceed',
                                         "It seems like some of Your atoms doesn't match this structure when comparing bader vs CONTCAR coordinates. \n \
                                         Check atoms positions. Are you sure you want to proceed?",
                                         QMessageBox.Yes | QMessageBox.No,
                                         QMessageBox.No)

        if all(matches) or reply == QMessageBox.Yes:
            self.clear_charge_labels()
            self.bader_data = bader.atoms
            self.bader_data_loaded = True
            self.bader_file = file_path
            self.charge_file = file_path
            self.lobster_charges = None
            self.charges_button_cb.setVisible(True)
            self.mulliken_charges_cb.setVisible(False)
            self.loewdin_charges_cb.setVisible(False)
            self.show_charge_labels()

    def selected_lobster_charges(self):
        if self.lobster_charges is None:
            return []
        return [(name, values) for name, values, checkbox in (
            ("Mulliken", self.lobster_charges.mulliken, self.mulliken_charges_cb),
            ("Löwdin", self.lobster_charges.loewdin, self.loewdin_charges_cb),
        ) if checkbox.isChecked()]

    def print_charge_sum(self):
        if self.lobster_charges is None:
            return self.print_bader_charge()
        indexes = self.structure_variable_control.get_selected_rows()
        charge_sets = self.selected_lobster_charges() or [
            ("Mulliken", self.lobster_charges.mulliken), ("Löwdin", self.lobster_charges.loewdin)]
        for name, values in charge_sets:
            print(f"{name}: {sum(values[index] for index in indexes)}")

    def print_separate_charges(self):
        if self.lobster_charges is None:
            return self.print_separate_bader_charges()
        indexes = self.structure_variable_control.get_selected_rows()
        charge_sets = self.selected_lobster_charges() or [
            ("Mulliken", self.lobster_charges.mulliken), ("Löwdin", self.lobster_charges.loewdin)]
        result = {}
        for name, values in charge_sets:
            result[name] = {}
            for index in indexes:
                atom = self.lobster_charges.symbols[index] + str(self.lobster_charges.atom_numbers[index])
                result[name][atom] = values[index]
                print(f"{name} {atom}: {values[index]}")
        return result

    def print_bader_charge(self):
        if self.bader_data_loaded:
            indexes = self.structure_variable_control.get_selected_rows()
            charges = np.array([float(self.bader_data[index][4]) for index in indexes])
            sum_charges = np.sum(charges)
            print(sum_charges)

    def print_separate_bader_charges(self):
        if self.bader_data_loaded:
            indexes = self.structure_variable_control.get_selected_rows()
            charges = [float(self.bader_data[index][4]) for index in indexes]
            atomic_symbols = [self.bader_data[index][5] for index in indexes]
            symb_and_num = [x+y for x, y in zip(atomic_symbols, [str(num) for num in indexes])]
            chg_dict = dict(zip(symb_and_num, charges))
            for key, value in chg_dict.items():
                print(key, ": ", value)
            return chg_dict

    def show_charge_labels(self, *_):
        self.clear_charge_labels()
        self.show_bader_charges(self.charges_button_cb.isChecked())
        charge_sets = self.selected_lobster_charges()
        if not charge_sets:
            return
        indices, coordinates = self.structure_variable_control.structure_control_widget.find_indices_between_planes()
        if not len(indices):
            return
        coords = [list(coordinates[index]) for index in indices]
        labels = ["\n".join(f"{name}: {values[index]:.2f}" for name, values in charge_sets) for index in indices]
        self.lobster_charges_actor = self.chg_plotter.add_point_labels(
            coords, labels, font_size=30, show_points=False, always_visible=True,
            shape=None, name="lobster_charges")

    def show_bader_charges(self, flag):
        if self.bader_charges_actor is not None:
            self.chg_plotter.remove_actor(self.bader_charges_actor)
            self.bader_charges_actor = None
        if self.bader_data_loaded and self.charges_button_cb.isChecked():
            indices, coordinates = self.structure_variable_control.structure_control_widget.find_indices_between_planes()
            if not len(indices):
                return
            coords = []
            baders = []

            bader_charges = [self.bader_data[index][4] for index in range(len(self.bader_data))]
            for i in range(len(indices)):
                coords.append(list(coordinates[indices[i]]))
                baders.append(bader_charges[indices[i]])
            self.bader_charges_actor = self.chg_plotter.add_point_labels(coords, baders, font_size=30,
                                                                         show_points=False, always_visible=True,
                                                                         shape=None)
            self.bader_charges_actor.SetVisibility(flag)
                  
    def update_data(self, data):
        self.clear_ddec_data()
        if self.current_contour_actor is not None:
            self.clear_contours()
        self.clear_charge_labels()
        self.bader_file = None
        self.charge_file = None
        self.bader_data_loaded = False
        self.lobster_charges = None
        for checkbox in (self.charges_button_cb, self.mulliken_charges_cb, self.loewdin_charges_cb):
            checkbox.setChecked(False)
        self.charges_button_cb.setVisible(True)
        self.mulliken_charges_cb.setVisible(False)
        self.loewdin_charges_cb.setVisible(False)

    def set_spin_type(self, type="total"):
        """ set the type of spin to visualise on charge
        density plot

        Parameters:
        --------------------------
        type: "total" | "spin" | "alfa" | "beta"
            "total" plots total charge density
            "spin" plots spin charge density
            "alfa" plots major spin charge density
            "beta" plots minor spin charge density
        """

        self.contour_type = type

    def perform_BO(self):
        if self.ddec_window is None:
            self.ddec_window = DDECAtomSelector(self)
            self.ddec_window.fragments_selected.connect(self.apply_ddec_fragments)
        if not self.ddec_window.isVisible():
            self.ddec_window.set_fragments(self.ddec_frag1_atoms, self.ddec_frag2_atoms)
        self.ddec_window.show()
        self.ddec_window.raise_()
        self.ddec_window.activateWindow()

    def apply_ddec_fragments(self, frag1, frag2):
        self.ddec_frag1_atoms = parse_atom_ranges(frag1)
        self.ddec_frag2_atoms = parse_atom_ranges(frag2)
        self.update_ddec_summary()
        self.show_ddec_bond_orders()

    def edit_volumetric_data(self):
        self.volume_editing_window = VolumetricDataEditingWindow(self)
        self.volume_editing_window.show()

    def perform_averaging(self):
        from charge_averaging_dialog import ChargeAveragingDialog
        dlg = ChargeAveragingDialog(self)
        dlg.exec_()

    #@profile
    def create_chgcar_data(self, file_path, init):
        """ creates data for plotting.  """

        chopping_factor = 1
        if not os.path.exists(file_path):
            return
        # freeze plotter rendering (it slows down reading CHGCAR, even if
        # it is in another thread
        self.chg_plotter.setup_render_thread(0)

        self.chg_file_paths.append(file_path)
        # read CHGCAR using ASE VaspChargeDensity class in CHGCARParser
        thread = CHGCARParser(file_path, 1)
        thread.file_path = file_path

        self.chg_threads.append(thread)
        thread.progress.connect(self.progress_window.update_progress)
        thread.change_label.connect(self.progress_window.change_label)

        # it runs in another thread, so we have to use start() to run
        # the worker thread
        thread.start()
        thread.finished.connect(lambda: self._on_chgcar_finished(thread, init))

    def _on_chgcar_finished(self, thread, init):
        self.chgcar_data[thread.file_path] = thread

        if thread.file_path == self.chg_file_path:
            has_spin = len(thread.all_numbers) > 1
            for channel in ("spin", "alfa", "beta"):
                self.spin_buttons[channel].setEnabled(has_spin)
            self.flip_spin_button.setEnabled(has_spin)
            if not has_spin and self.contour_type in ("spin", "alfa", "beta"):
                self.contour_type = "total"

        if init:
            self.add_contours()
        self.close_progress_window()
        self._after_reading()

        # chgcar_data keeps using this QThread as the loaded CHGCAR model.
        # Deleting its Qt object here leaves a dead wrapper in that dictionary.
        self.chg_threads.remove(thread)

        if hasattr(self, "volume_editing_window"):
            self.volume_editing_window.notify_chgcar_loaded(thread.file_path)

    def update_eps(self):
        """ update isosurface value with slider """
        self.eps = self.chg_eps_slider.value() / 100

    def change_eps_label(self, value):
        """ updates the isosurface value label

        Parameters:
        -----------------
        value : int
            Passed by slider

        """

        self.chg_eps_value_label.setText(str(value/100))

    def get_chopping_factor(self):
        voxel_size = self.chgcar_data[self.chg_file_path].voxel_size()
        optimal_size = 0.25
        grid = self.chgcar_data[self.chg_file_path].chgcar._grid
        common_divisors = self.chgcar_data[self.chg_file_path].common_divisors(*grid)
        if voxel_size[0] < optimal_size:
            chop = optimal_size / voxel_size[0]
            if int(chop) not in common_divisors:
                chop = int(chop) - 1
            else:
                chop = int(chop)
            return chop
        else:
            return 1

    def get_volumetric_data(self, chopping_factor, density_type=None):
        data = self.chgcar_data.get(getattr(self, "chg_file_path", None))
        if data is None:
            return None
        density_type = density_type or self.contour_type
        if density_type == "total":
            grid = data.all_numbers[0]
        elif density_type in ("spin", "alfa", "beta") and len(data.all_numbers) > 1:
            if density_type == "spin":
                grid = data.all_numbers[1]
            else:
                if data.alfa is None or data.beta is None:
                    data.calc_alfa_beta()
                grid = getattr(data, density_type)
        else:
            return None
        return data.chop(grid, chopping_factor)

    #@profile
    def add_contours(self):
        """ creates the isosurface contours from charge density data """

        if self.chgcar_data.get(self.chg_file_path) is None:
            # if no charge data was loaded, print message
            print("no data was found")
            return
        chopping_factor = self.get_chopping_factor()

        if self.current_contour_actor is not None:
            self.chg_plotter.remove_actor(self.current_contour_actor)

        volumetric_data = self.get_volumetric_data(chopping_factor)
        if volumetric_data is None:
            return

        max_val = np.max(volumetric_data)
        min_val = np.min(volumetric_data)
        largest_value = np.max([np.abs(max_val), np.abs(min_val)])

        basis = self.chgcar_data[self.chg_file_path].atoms.cell[:]

        nx, ny, nz = volumetric_data.shape

        from vtk.util import numpy_support
        vtk_data = numpy_support.numpy_to_vtk(num_array=volumetric_data.ravel(order='F'), deep=False, array_type=vtk.VTK_DOUBLE)
        vtk_data.SetName("values")

        # Create vtkImageData
        image_data = vtk.vtkImageData()
        image_data.SetDimensions(nx, ny, nz)
        image_data.SetSpacing(1 / (nx - 1), 1 / (ny - 1), 1 / (nz - 1))
        image_data.SetOrigin(0.0, 0.0, 0.0)
        image_data.GetPointData().SetScalars(vtk_data)

        # Cast to vtkUnstructuredGrid (vtkTransformFilter needs PointSet)
        geometry_filter = vtk.vtkImageDataToPointSet()
        geometry_filter.SetInputData(image_data)
        geometry_filter.Update()

        # Now warp the ImageData using vtkTransformFilter
        transform = vtk.vtkTransform()
        basis = basis.T
        transform.SetMatrix([
            basis[0, 0], basis[0, 1], basis[0, 2], 0,
            basis[1, 0], basis[1, 1], basis[1, 2], 0,
            basis[2, 0], basis[2, 1], basis[2, 2], 0,
            0, 0, 0, 1
        ])

        # Apply transform using a transform filter
        transform_filter = vtk.vtkTransformFilter()
        transform_filter.SetTransform(transform)
        transform_filter.SetInputConnection(geometry_filter.GetOutputPort())  # ImageData → UnstructuredGrid
        transform_filter.Update()

        # === Replace PyVista contour with vtkContourFilter ===
        contour_filter = vtk.vtkContourFilter()
        contour_filter.SetInputConnection(transform_filter.GetOutputPort())

        # Set isosurface values
        if self.contour_type == "spin" :
            if largest_value> 0.5:
                contour_filter.SetValue(0, -self.eps * largest_value)
                contour_filter.SetValue(1, self.eps * largest_value)
            else:
                print("there is no spin polarization. Your structure is non-magnetic")
                contour_filter.SetValue(0, largest_value)
        else:
            contour_filter.SetValue(0, -self.eps * largest_value)
            contour_filter.SetValue(1, self.eps * largest_value)

        contour_filter.Update()

        # === Create lookup table with your colors ===
        lut = vtk.vtkLookupTable()
        lut.SetNumberOfTableValues(2)
        lut.SetRange(-self.eps * largest_value, self.eps * largest_value)
        lut.SetTableValue(0, 0.0, 1.0, 1.0, 1.0)  # Light blue
        lut.SetTableValue(1, 1.0, 1.0, 0.0, 1.0)  # Yellow
        lut.Build()

        # === Create a mapper ===
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(contour_filter.GetOutputPort())  # Use your vtkContourFilter output
        mapper.SetLookupTable(lut)
        mapper.SetScalarRange(-self.eps * largest_value, self.eps * largest_value)
        mapper.SetColorModeToMapScalars()
        mapper.ScalarVisibilityOn()

        # === Create the actor ===
        contour_actor = vtk.vtkActor()
        contour_actor.SetMapper(mapper)
        contour_actor.GetProperty().SetOpacity(1.0)  # Fully opaque
        contour_actor.GetProperty().SetInterpolationToPhong()  # Optional smooth shading

        self.current_contour_actor = contour_actor
        # add contours to a plotter
        try:
            self.chg_plotter.add_actor(contour_actor)
        except ValueError:
            print("Empty contour - check epsilon or - if You want to plot spin density - structure is non-magnetic")

    def clear_contours(self):
        """ removes the contours from plotter """

        actor = self.current_contour_actor
        if actor is not None:
            self.chg_plotter.remove_actor(actor)
            self.current_contour_actor = None
        print('cleared')

    def select_chg_file(self):
        """
        functon to create window with charge density file choose.
        When button is clicked first, it will load CHGCAR from chg_file_path, if it exists.
        When clicked again (or is there is no CHGCAR), it will open file dialog
        """
        if os.path.exists(self.chg_file_path) and self.chg_button_counter == 0:
            self.process_chg_file(self.chg_file_path)
        else:
            file_dialog = QFileDialog()
            file_dialog.setDirectory(self.chg_file_path)
            file_path, _ = file_dialog.getOpenFileName(self, "choose charge density file")
            if file_path:
                self.chg_file_path = file_path
                self.process_chg_file(self.chg_file_path)
        self.chg_button_counter += 1

    def process_chg_file(self, file_path, init=True):
        """
        function to process CHGCAR file
        """
        self.progress_window = DialogWIndow(file_path)
        self.progress_window.setWindowFlags(QtCore.Qt.WindowStaysOnTopHint)
        self.progress_window.show()
        if init:
            self.chg_file_path = file_path
        self.create_chgcar_data(self.chg_file_path, init)

    def close_progress_window(self):
        self.progress_window.close()

    def _after_reading(self):
        self.chg_plotter.setup_render_thread(5)

    def add_flip_box_widget(self):
        if self.box_widget is None:
            bounds, transform = self._camera_box_placement()
            self.box_widget = self.chg_plotter.add_box_widget(
                self.box_widget_callback, bounds=bounds, factor=1.0
            )
            self.box_widget.SetTransform(transform)
            # PyVista calls the callback before the camera transform is applied.
            box = vtk.vtkPolyData()
            self.box_widget.GetPolyData(box)
            self.box_widget_callback(box)
            self.chg_plotter.reset_camera_clipping_range()
            self.chg_plotter.render()
        else:
            QMessageBox.warning(self, "Error", "Box widget already on the screen")

    def _camera_box_placement(self):
        """Fit a camera-aligned box to 80% of the current renderer viewport."""
        renderer = self.chg_plotter.renderer
        camera = renderer.GetActiveCamera()
        renderer.SetWorldPoint(*camera.GetFocalPoint(), 1.0)
        renderer.WorldToDisplay()
        focal_depth = renderer.GetDisplayPoint()[2]
        origin_x, origin_y = renderer.GetOrigin()
        width, height = renderer.GetSize()
        center_x, center_y = origin_x + width / 2, origin_y + height / 2

        def world_point(x, y):
            renderer.SetDisplayPoint(x, y, focal_depth)
            renderer.DisplayToWorld()
            point = np.asarray(renderer.GetWorldPoint())
            return point[:3] / point[3]

        center = world_point(center_x, center_y)
        horizontal = world_point(center_x + 0.4 * width, center_y) - center
        vertical = world_point(center_x, center_y + 0.4 * height) - center
        half_width, half_height = np.linalg.norm(horizontal), np.linalg.norm(vertical)
        right, up = horizontal / half_width, vertical / half_height
        backward = np.cross(right, up)

        if not camera.GetParallelProjection():
            # Fit the nearest face, which appears largest in perspective. The
            # depth equals the horizontal width, so half-depth is half-width.
            scale = camera.GetDistance() / (camera.GetDistance() + half_width)
            half_width *= scale
            half_height *= scale

        matrix = vtk.vtkMatrix4x4()
        for column, direction in enumerate((right, up, backward, center)):
            for row in range(3):
                matrix.SetElement(row, column, direction[row])
        transform = vtk.vtkTransform()
        transform.SetMatrix(matrix)
        bounds = (-half_width, half_width, -half_height, half_height, -half_width, half_width)
        return bounds, transform

    def remove_flip_box_widget(self):
        self.chg_plotter.clear_box_widgets()
        self.box_widget = None

    def box_widget_callback(self, widget):
        bounds = widget.GetBounds()
        self.box_bounds = bounds

    def _box_density_blocks(self, shape, cell):
        """Yield bounded grid slices and masks inside the live oriented box."""
        box = vtk.vtkPolyData()
        self.box_widget.GetPolyData(box)
        corners = np.array([box.GetPoint(i) for i in range(8)])
        planes = vtk.vtkPlanes()
        self.box_widget.GetPlanes(planes)
        normals = np.array([planes.GetNormals().GetTuple3(i) for i in range(6)])
        origins = np.array([planes.GetPoints().GetPoint(i) for i in range(6)])

        # Match add_contours: index / (shape - 1), then the full cell matrix.
        intervals = np.maximum(np.asarray(shape) - 1, 1)
        corner_indices = (corners @ np.linalg.inv(cell)) * intervals
        lower = np.clip(np.floor(corner_indices.min(axis=0)).astype(int), 0, shape)
        upper = np.clip(np.ceil(corner_indices.max(axis=0)).astype(int) + 1, 0, shape)
        if np.any(upper <= lower):
            return

        steps = cell / intervals[:, None]
        coefficients = normals @ steps.T
        offsets = np.einsum('ij,ij->i', normals, origins)
        tolerance = 1e-9 * max(1.0, np.max(np.abs(cell)), np.max(np.abs(corners)))
        y = np.arange(lower[1], upper[1])[None, :, None]
        z = np.arange(lower[2], upper[2])[None, None, :]
        # Bound temporary masks and distance arrays to about one million points.
        chunk_size = max(1, 1_000_000 // ((upper[1] - lower[1]) * (upper[2] - lower[2])))
        for start in range(lower[0], upper[0], chunk_size):
            stop = min(start + chunk_size, upper[0])
            x = np.arange(start, stop)[:, None, None]
            inside = np.ones((stop - start, y.size, z.size), dtype=bool)
            for (a, b, c), offset in zip(coefficients, offsets):
                inside &= a * x + b * y + c * z - offset <= tolerance
            yield (slice(start, stop), slice(lower[1], upper[1]), slice(lower[2], upper[2])), inside

    def change_charge_density(self, density_type, factor, add_contours=True):
        """
        Change charge density only at grid points inside the rotated box.
        Args:
            density_type (str): type of charge density to change: total, spin, alfa, beta
            factor (float): factor to change the density grid (eg, -1, 0, 1.2)
        Returns:
            charge density grid of a given type
        """
        if density_type not in ['total', 'spin', 'alfa', 'beta']:
            return
        data = self.get_volumetric_data(1, density_type)
        if data is None or self.box_widget is None:
            return

        charge = self.chgcar_data[self.chg_file_path]
        cell = np.asarray(charge.atoms.cell, dtype=float)
        for region, inside in self._box_density_blocks(data.shape, cell):
            block = data[region]
            block[inside] *= factor
        charge.alfa = None
        charge.beta = None
        if add_contours:
            self.add_contours()

    def flip_spin_density(self):
        """Flip spin density inside the rotated box."""
        if len(self.chgcar_data[self.chg_file_path].all_numbers) < 2:
            return
        self.change_charge_density('spin', -1)

    def remove_density(self):
        """Remove total and spin density inside the rotated box."""
        if self.box_widget is None:
            return
        self.change_charge_density('total', 0, add_contours=False)
        if len(self.chgcar_data[self.chg_file_path].all_numbers) > 1:
            self.change_charge_density('spin', 0, add_contours=False)
        self.add_contours()

    def matrix_to_ase_matrix(self, matrix):
        x = matrix[0]
        y = matrix[1]
        z = matrix[2]
        ase_matrix = ((x, 0, 0), (0, y, 0), (0, 0, z))
        return ase_matrix

    def make_charge_supercell(self, matrix):
        """ make a supercell from CHGCAR data
        Args:
            matrix (array): an array of (X, Y, Z) factors to duplicate in selected directions
        """
        z = matrix[0]
        y = matrix[1]
        x = matrix[2]
        total_supercell = np.tile(self.chgcar_data[self.chg_file_path].all_numbers[0], (z, y, x))
        grids = [total_supercell]
        if len(self.chgcar_data[self.chg_file_path].all_numbers) > 1:
            grids.append(np.tile(self.chgcar_data[self.chg_file_path].all_numbers[1], (z, y, x)))
        self.chgcar_data[self.chg_file_path].all_numbers = grids
        self.chgcar_data[self.chg_file_path].alfa = None
        self.chgcar_data[self.chg_file_path].beta = None

        multiplication = x * y * z
        aug_dict, aug_leftovers = self.chgcar_data[self.chg_file_path].read_augmentation(self.chgcar_data[self.chg_file_path].aug)
        new_aug_dict, new_aug_leftovers = self.chgcar_data[self.chg_file_path].tile_dict_and_list(aug_dict, aug_leftovers, multiplication)
        new_aug = self.chgcar_data[self.chg_file_path].rebuild_string(new_aug_dict, new_aug_leftovers)
        self.chgcar_data[self.chg_file_path].aug = new_aug
        if len(grids) > 1 and self.chgcar_data[self.chg_file_path].aug_diff:
            aug_diff_dict, aug_diff_leftovers = self.chgcar_data[self.chg_file_path].read_augmentation(self.chgcar_data[self.chg_file_path].aug_diff)
            new_aug_diff_dict, new_aug_diff_leftovers = self.chgcar_data[self.chg_file_path].tile_dict_and_list(aug_diff_dict, aug_diff_leftovers, multiplication)
            self.chgcar_data[self.chg_file_path].aug_diff = self.chgcar_data[self.chg_file_path].rebuild_string(new_aug_diff_dict, new_aug_diff_leftovers)
        print("done")

    def make_atoms_supercell(self, matrix, write_buffer=True):
        """ make a supercell from atoms. If CONTCAR or POSCAR exists, constraints will be added
        Args:
            matrix (array): an array of (X, Y, Z) factors to duplicate in selected directions
        """
        from  ase.io import read, write
        from  ase.build import make_supercell
        import io

        chgcar = read(self.chg_file_path, format='vasp')
        atoms = chgcar
        dir = os.path.dirname(self.chg_file_path)
        contcar = os.path.join(dir, 'CONTCAR')
        poscar = os.path.join(dir, 'POSCAR')

        filename = None
        const_atoms = None
        for f in [contcar, poscar]:
            if os.path.isfile(f):
                filename = f
                break

        if filename:
            const_atoms = read(filename, format='vasp')
            constraints = const_atoms.constraints
            atoms.constraints = constraints
        else:
            print("Neither CONTCAR nor POSCAR found. No constraints will be added")

        ase_matrix = self.matrix_to_ase_matrix(matrix)
        supercell_atoms = make_supercell(atoms, ase_matrix, order="atom-major")
        if write_buffer:
            self.buffer = io.StringIO()
            write(self.buffer, supercell_atoms, format='vasp')

        return supercell_atoms

    def read_supercell_to_vaspy(self, matrix):
        from ase.io import write, read
        import tempfile
        chg_path = self.chg_file_path
        supercell = self.make_atoms_supercell(matrix, write_buffer=True)

        # create temporary directory automatically
        tmpdir = tempfile.mkdtemp(prefix="vaspviewer_")

        # write POSCAR there
        write(os.path.join(tmpdir, "POSCAR"), supercell)

        # emit path exactly as your app expects
        self.load_data.emit(tmpdir)

        self.chg_file_path = chg_path
        # update internal CHGCAR data
        chg = self.chgcar_data[self.chg_file_path]
        chg._unit_cell_vectors = supercell.cell[:]
        chg.atoms = supercell
        chg._scale_factor = 1
        chg._grid = np.shape(chg.all_numbers[0])

        self.add_contours()

    def make_supercell(self):
        dialog = SupercellShapeDialog(initial_values=(2,2,1))

        if not dialog.exec_() == QDialog.Accepted:
            return
        else:
            matrix = dialog.get_values()
            print("User selected:", matrix)
            self.make_charge_supercell(matrix)
            self.read_supercell_to_vaspy(matrix)
            self.supercell_made = True


    def delete_atom(self, index):
        #print(f'index from chgcar tab {index}')

        idx = index + 1
        if self.chg_file_path in self.chgcar_data:
            def new_dict(old_dict):
                return {i + 1: v for i, (_, v) in enumerate(sorted(old_dict.items()))}
            data = self.chgcar_data[self.chg_file_path]
            for attribute in ("aug", "aug_diff"):
                augmentation = getattr(data, attribute)
                if not augmentation:
                    continue
                aug_dict, leftovers = data.read_augmentation(augmentation)
                aug_dict.pop(idx, None)
                if index < len(leftovers):
                    del leftovers[index]
                setattr(data, attribute, data.rebuild_string(new_dict(aug_dict), leftovers))

    def create_header_when_deleted(self):
        if self.chg_file_path in self.chgcar_data:
            import io
            stream = io.StringIO()
            self.structure_variable_control.save_poscar(stream)
            self.chgcar_data[self.chg_file_path].create_new_header(stream)
            stream.close()

    def write_chgcar(self):
        file_dialog = QFileDialog()
        file_dialog.setDirectory(self.chg_file_path)
        file_path, _ = file_dialog.getSaveFileName()
        if file_path:
            #if self.supercell_made is not None:
            #    self.chgcar_data[self.chg_file_path].create_new_header(self.buffer)

            self.chgcar_data[self.chg_file_path].save_all_file(
                file_path,
                [self.chgcar_data[self.chg_file_path].all_numbers[0]],
                ([self.chgcar_data[self.chg_file_path].all_numbers[1]]
                 if len(self.chgcar_data[self.chg_file_path].all_numbers) > 1 else None),
                self.chgcar_data[self.chg_file_path].aug,
                self.chgcar_data[self.chg_file_path].aug_diff
            )
        print("done")

    def closeEvent(self, QCloseEvent):
        """former closeEvent in case of many interactors"""
        super().closeEvent(QCloseEvent)
        self.chg_plotter.Finalize()


class SupercellShapeDialog(QDialog):
    """ Dialog Window for choosing a supercell shape"""
    def __init__(self, parent=None, initial_values=(1,1,1)):
        super().__init__(parent)
        self.setWindowTitle("Enter three integers")

        layout = QVBoxLayout(self)

        # Create spinboxes
        self.spin1 = QSpinBox()
        self.spin2 = QSpinBox()
        self.spin3 = QSpinBox()

        # Optional: set ranges
        for spin in (self.spin1, self.spin2, self.spin3):
            spin.setRange(-1000, 1000)

        # Set initial values
        self.spin1.setValue(initial_values[0])
        self.spin2.setValue(initial_values[1])
        self.spin3.setValue(initial_values[2])

        # Add to layout with labels
        for i, spin in enumerate((self.spin1, self.spin2, self.spin3), start=1):
            row = QHBoxLayout()
            row.addWidget(QLabel(f"Value {i}:"))
            row.addWidget(spin)
            layout.addLayout(row)

        # Buttons
        button_row = QHBoxLayout()
        ok_btn = QPushButton("OK")
        cancel_btn = QPushButton("Cancel")
        ok_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)
        button_row.addWidget(ok_btn)
        button_row.addWidget(cancel_btn)

        layout.addLayout(button_row)

    def get_values(self):
        return (self.spin1.value(), self.spin2.value(), self.spin3.value())

class DDECAtomSelector(QWidget):
    fragments_selected = QtCore.pyqtSignal(str, str)  # frag1, frag2
    def __init__(self, parent):
        super().__init__(parent, QtCore.Qt.Window)
        self.parent = parent
        self.setWindowFlags(QtCore.Qt.Window | QtCore.Qt.WindowStaysOnTopHint)
        self.frag1_atoms = []
        self.frag2_atoms = []

        self.init_ui()
        self.set_fragments([], [])

    def init_ui(self):
        self.setWindowTitle("Fragment Selector")

        # Buttons
        self.btn_frag1 = QPushButton("Use selected atoms for fragment 1")
        self.btn_frag2 = QPushButton("Use selected atoms for fragment 2")

        # Labels to show selected atoms
        self.label_frag1 = QLabel("[]")
        self.label_frag2 = QLabel("[]")
        self.label_frag1.setWordWrap(True)
        self.label_frag2.setWordWrap(True)

        # Connect buttons
        self.btn_frag1.clicked.connect(self.handle_frag1)
        self.btn_frag2.clicked.connect(self.handle_frag2)

        # Layouts
        layout_frag1 = QHBoxLayout()
        layout_frag1.addWidget(self.btn_frag1)
        layout_frag1.addWidget(self.label_frag1)

        layout_frag2 = QHBoxLayout()
        layout_frag2.addWidget(self.btn_frag2)
        layout_frag2.addWidget(self.label_frag2)

        main_layout = QVBoxLayout()
        hint = QLabel("Select atoms in the structure or atom table, then assign each fragment. "
                      "Leave fragment 2 empty to use all other atoms.")
        hint.setWordWrap(True)
        main_layout.addWidget(hint)
        main_layout.addLayout(layout_frag1)
        main_layout.addLayout(layout_frag2)
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.ok_button = QPushButton("OK")
        self.cancel_button = QPushButton("Cancel")
        self.ok_button.clicked.connect(self.confirm_selection)
        self.cancel_button.clicked.connect(self.close)
        buttons.addWidget(self.ok_button)
        buttons.addWidget(self.cancel_button)
        main_layout.addLayout(buttons)

        self.setLayout(main_layout)
        self.resize(520, 200)

    def set_fragments(self, fragment1, fragment2):
        self.frag1_atoms = sorted(set(fragment1))
        self.frag2_atoms = sorted(set(fragment2))
        self.frag1_formatted_atoms = self.format_atoms(self.frag1_atoms)
        self.frag2_formatted_atoms = self.format_atoms(self.frag2_atoms)
        self.label_frag1.setText(self.frag1_formatted_atoms)
        self.label_frag2.setText(self.frag2_formatted_atoms)

    # -------- Button handlers --------

    def handle_frag1(self):
        self.frag1_atoms = self.choose_atoms_frag1()
        formatted = self.format_atoms(self.frag1_atoms)
        self.label_frag1.setText(formatted)
        self.frag1_formatted_atoms = formatted

    def handle_frag2(self):
        self.frag2_atoms = self.choose_atoms_frag2()
        formatted = self.format_atoms(self.frag2_atoms)
        self.label_frag2.setText(formatted)
        self.frag2_formatted_atoms = formatted

    def choose_atoms_frag1(self):
        frag = self.parent.structure_variable_control.print_selected_atoms(print_atoms=False)
        return frag

    def choose_atoms_frag2(self):
        frag = self.parent.structure_variable_control.print_selected_atoms(print_atoms=False)
        return frag

    # -------- Formatting logic --------

    @staticmethod
    def format_atoms(atom_list):
        if not atom_list:
            return "[]"

        atom_list = sorted(set(atom_list))
        result = []
        start = atom_list[0]
        prev = atom_list[0]

        for num in atom_list[1:]:
            if num == prev + 1:
                prev = num
            else:
                result.append(DDECAtomSelector._format_range(start, prev))
                start = num
                prev = num

        result.append(DDECAtomSelector._format_range(start, prev))

        return ",".join(result)

    @staticmethod
    def _format_range(start, end):
        length = end - start + 1
        if length >= 3:
            return f"{start}-{end}"
        elif length == 2:
            return f"{start}, {end}"
        else:
            return f"{start}"

    def confirm_selection(self):
        if not self.frag1_atoms:
            QMessageBox.warning(self, "Cannot choose fragments", "Fragment 1 cannot be empty.")
            return
        if set(self.frag1_atoms) & set(self.frag2_atoms):
            QMessageBox.warning(self, "Cannot choose fragments", "The two fragments must not share atoms.")
            return
        frag2 = self.frag2_formatted_atoms if self.frag2_atoms else ""
        self.fragments_selected.emit(self.frag1_formatted_atoms, frag2)
        self.close()

import sys
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QComboBox, QLabel, QFileDialog, QScrollArea
)


class RowWidget(QWidget):
    def __init__(self, parent_window):
        super().__init__()
        self.parent_window = parent_window  # reference to main window

        layout = QHBoxLayout(self)

        self.combo = QComboBox()
        self.combo.addItems(["add", "subtract", "multiply", "divide"])

        self.file_btn = QPushButton("Choose file")
        self.file_label = QLabel("No file selected")
        self.file_path = None

        self.remove_btn = QPushButton("−")  # remove button
        self.remove_btn.setFixedWidth(30)

        self.file_btn.clicked.connect(self.choose_file)
        self.remove_btn.clicked.connect(self.remove_row)

        layout.addWidget(self.combo)
        layout.addWidget(self.file_btn)
        layout.addWidget(self.file_label)
        layout.addWidget(self.remove_btn)

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select file", self.parent_window.parent.chg_file_path)
        if path:
            import os
            self.file_path = path
            self.file_label.setText(os.path.basename(path))

    def get_data(self):
        return self.combo.currentText(), self.file_path

    def remove_row(self):
        # Remove this widget from layout and main list
        self.setParent(None)
        self.parent_window.rows.remove(self)


class VolumetricDataEditingWindow(QWidget):
    def __init__(self, chgcar_widget):
        super().__init__()
        self.parent = chgcar_widget
        self.vol_editing_paths = []
        self.operations_queue = []
        self.pending_paths = []
        self.setWindowTitle("File Math Processor")
        self.resize(600, 400)

        main_layout = QVBoxLayout(self)

        # Scroll area for many rows
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)

        self.container = QWidget()
        self.rows_layout = QVBoxLayout(self.container)

        self.scroll.setWidget(self.container)

        main_layout.addWidget(self.scroll)

        is_chgcar_loaded = self.check_main_outcar()
        msg_layout = QHBoxLayout(self)
        msg_text = QLabel(is_chgcar_loaded)
        msg_layout.addWidget(msg_text)
        main_layout.addLayout(msg_layout)

        # Buttons
        btn_layout = QHBoxLayout()

        self.add_btn = QPushButton("+")
        self.do_btn = QPushButton("Do Math")

        btn_layout.addWidget(self.add_btn)
        btn_layout.addStretch()
        btn_layout.addWidget(self.do_btn)

        main_layout.addLayout(btn_layout)

        self.rows = []

        self.add_btn.clicked.connect(self.add_row)
        self.do_btn.clicked.connect(self.process)

        # Start with one row
        self.add_row()

    def check_main_outcar(self):
        if self.parent.chgcar_data == {}:
            msg = "No main CHGCAR data found! To manipulate grid density, load a CHGCAR first"
        else:
            msg = ""
        return msg

    def add_row(self):
        row = RowWidget(self)
        self.rows.append(row)
        self.rows_layout.addWidget(row)

    import numpy as np

    def process(self):
        if getattr(self.parent, "chg_file_path", None) not in self.parent.chgcar_data:
            print("No main CHGCAR loaded!")
            return

        self.operations_queue = []  # store (operation, filepath)

        for row in self.rows:
            op, path = row.get_data()
            if path:
                self.operations_queue.append((op, path))

        if not self.operations_queue:
            print("Nothing to load")
            return

        self.pending_paths = [path for _, path in self.operations_queue]
        for path in tuple(self.pending_paths):
            self.parent.create_chgcar_data(path, init=False)

        print("Loading files asynchronously...")

    def notify_chgcar_loaded(self, path):
        if path not in self.pending_paths:
            return
        self.pending_paths.remove(path)

        if not self.pending_paths:
            print("All files loaded — performing math")
            self.perform_math()

    def perform_math(self):
        main_chg = self.parent.chgcar_data[self.parent.chg_file_path]

        main_total = main_chg.all_numbers[0]
        main_spin = main_chg.all_numbers[1] if len(main_chg.all_numbers) > 1 else None

        for op, path in self.operations_queue:
            thread = self.parent.chgcar_data[path]

            grid_total = thread.all_numbers[0]
            grid_spin = thread.all_numbers[1] if len(thread.all_numbers) > 1 else None

            if grid_total.shape != main_total.shape:
                print("Shape mismatch:", path)
                continue

            # ---- TOTAL CHANNEL ----
            self.apply_operation(main_total, grid_total, op)

            # ---- SPIN CHANNEL ----
            if main_spin is not None and grid_spin is not None:
                if grid_spin.shape == main_spin.shape:
                    self.apply_operation(main_spin, grid_spin, op)
                else:
                    print("Spin shape mismatch:", path)
            elif main_spin is not None or grid_spin is not None:
                print("Skipping spin channel; it is missing from one CHGCAR:", path)

        main_chg.alfa = None
        main_chg.beta = None

        # add contours
        self.parent.add_contours()
        print("Math completed.")

    def apply_operation(self, target, other, op):
        if op == "add":
            target += other

        elif op == "subtract":
            target -= other

        elif op == "multiply":
            target *= other

        elif op == "divide":
            with np.errstate(divide='ignore', invalid='ignore'):
                np.divide(target, other, out=target, where=other != 0)
