import vtk

from vasp_data import VaspData
from planes_dialog import PlanesDialog, ScenePlane, miller_plane
import os
import sys
import json
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QLabel, QHBoxLayout,
                             QSlider, QSplitter, QTableWidget, QTableWidgetItem, QHeaderView,
                             QPushButton, QCheckBox)
from PyQt5.QtGui import QFont, QIcon
from PyQt5 import QtCore
from scipy.spatial.distance import pdist, squareform
import numpy as np
import pyqtgraph as pg
from vtkmodules.vtkCommonColor import vtkNamedColors
from vtkmodules.vtkFiltersSources import vtkSphereSource,  vtkLineSource, vtkPlaneSource
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkPolyLine
from vtkmodules.vtkRenderingCore import vtkActor2D, vtkPolyDataMapper2D, vtkRenderer
from vtkmodules.vtkRenderingCore import vtkCoordinate
import platform
from vtk import vtkCamera, vtkAreaPicker, vtkInteractorStyleRubberBandPick
import QVTKRenderWindowInteractor as QVTK
QVTKRenderWindowInteractor = QVTK.QVTKRenderWindowInteractor
colors = vtkNamedColors()


class ReadNebData:
    def __init__(self, dir):
        self.dir = dir
        self.neb_dirs = []
        self.max_min_dirs = self.find_start_stop_dirs()
        self.image_data = {}
        self.neb_energies = []
        self.neb_positions = []
        self.neb_magnetizations = []
        self.start_stop_energies = []
        self.start_stop_positions = []
        self.start_stop_magnetizations = []

        self.parse_start_stop_dirs()
        self.parse_middle_dirs()

    def find_start_stop_dirs(self):
        self.neb_dirs = sorted(
            (item for item in os.listdir(self.dir)
             if item.isdigit() and os.path.isdir(os.path.join(self.dir, item))),
            key=lambda item: (int(item), item),
        )
        if len(self.neb_dirs) < 2:
            raise ValueError(f"At least two numbered NEB image directories are required in {self.dir}")
        return [self.neb_dirs[0], self.neb_dirs[-1]]

    def parse_middle_dirs(self):
        for item in self.neb_dirs[1:-1]:
            neb_dir = os.path.join(self.dir, item)
            data = VaspData(neb_dir, parse_doscar=False)
            self.image_data[item] = data
            try:
                self.neb_energies.append(data.outcar_data.find_energy())
                self.neb_positions.append(data.outcar_data.find_coordinates())
                self.neb_magnetizations.append(data.outcar_data.magnetizations)
            except:
                self.neb_energies.append([np.min(np.array(self.start_stop_energies))])
                self.neb_positions.append([data.coordinates])
                self.neb_magnetizations.append([[1]*72])

    def parse_start_stop_dirs(self):
        for item in self.max_min_dirs:
            neb_dir = os.path.join(self.dir, item)
            if os.path.isdir(neb_dir) and item in self.max_min_dirs:
                self.data = VaspData(neb_dir, parse_doscar=False)
                self.image_data[item] = self.data
                self.start_stop_positions.append(self.data.outcar_coordinates[-1])
                self.start_stop_energies.append(self.data.outcar_energies[-1])
                self.start_stop_magnetizations.append(self.data.outcar_data.magnetizations[-1])


class NebWindow(QMainWindow):
    planes_changed = QtCore.pyqtSignal()

    def __init__(self, parent=None, show=True, directory=None):
        """ Initialize GUI """
        super().__init__()

        QMainWindow.__init__(self, parent)
        if directory is not None:
            self.dir = os.fspath(directory)
        elif platform.system() == 'Linux':
            self.dir = './'
        else:
            #dir = "D:\\syncme\\modelowanie DFT\\co3o4_new_new\\9.deep_o2_reduction\\5.newest_after_statistics\\2.NEB\\1.2ominus_o2ads\\3.NEB\\4.again_with_converged_wavecars\\3.dummy"
            self.dir = "D:\\syncme\\modelowanie DFT\\co3o4_new_new\\9.deep_o2_reduction\\5.newest_after_statistics\\2.NEB\\1.2ominus_o2ads\\3.NEB\\4.again_with_converged_wavecars\\2.NEB"
        self.neb = ReadNebData(self.dir)

        script_dir = os.path.dirname(__file__)
        self.icon_path = os.path.join(script_dir, 'icons')
        colors_file = os.path.join(script_dir, 'elementColorSchemes.json')
        with open(colors_file, 'r') as file:
            self.color_data = json.load(file)
        self.atom_colors = [self.color_data[self.neb.data.symbols[i]] for i in range(len(self.neb.data.atoms_symb_and_num))]
        self.original_colors = {}
        self.selected_actors = []
        self.actors = []
        self.planes = []
        self.planes_dialog = None
        self._plane_number = 0
        self.icohp_matrix_viewer_window = None
        self.init_UI()

    def viewport_border(self, renderer, sides, border_color, border_width):
        """
        Set a border around a viewport.

        :param renderer: The renderer corresponding to the viewport.
        :param sides: An array of boolean corresponding to [top, left, bottom, right]
        :param border_color: The color of the border.
        :param border_width: The width of the border.
        :return:
        """
        colors = vtkNamedColors()

        # Points start at upper right and proceed anti-clockwise.
        points = vtkPoints()
        points.SetNumberOfPoints(4)
        points.InsertPoint(0, 1, 1, 0)
        points.InsertPoint(1, 0, 1, 0)
        points.InsertPoint(2, 0, 0, 0)
        points.InsertPoint(3, 1, 0, 0)

        cells = vtkCellArray()
        cells.Initialize()

        if sides[0]:
            # Top
            top = vtkPolyLine()
            top.GetPointIds().SetNumberOfIds(2)
            top.GetPointIds().SetId(0, 0)
            top.GetPointIds().SetId(1, 1)
            cells.InsertNextCell(top)
        if sides[1]:
            # Left
            left = vtkPolyLine()
            left.GetPointIds().SetNumberOfIds(2)
            left.GetPointIds().SetId(0, 1)
            left.GetPointIds().SetId(1, 2)
            cells.InsertNextCell(left)
        if sides[2]:
            # Bottom
            bottom = vtkPolyLine()
            bottom.GetPointIds().SetNumberOfIds(2)
            bottom.GetPointIds().SetId(0, 2)
            bottom.GetPointIds().SetId(1, 3)
            cells.InsertNextCell(bottom)
        if sides[3]:
            # Right
            right = vtkPolyLine()
            right.GetPointIds().SetNumberOfIds(2)
            right.GetPointIds().SetId(0, 3)
            right.GetPointIds().SetId(1, 0)
            cells.InsertNextCell(right)

        # Now make the polydata and display it.
        poly = vtkPolyData()
        poly.Initialize()
        poly.SetPoints(points)
        poly.SetLines(cells)

        # Use normalized viewport coordinates since
        # they are independent of window size.
        coordinate = vtkCoordinate()
        coordinate.SetCoordinateSystemToNormalizedViewport()

        mapper = vtkPolyDataMapper2D()
        mapper.SetInputData(poly)
        mapper.SetTransformCoordinate(coordinate)

        actor = vtkActor2D()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(colors.GetColor3d(border_color))

        # Line width should be at least 2 to be visible at extremes.
        actor.GetProperty().SetLineWidth(border_width)

        renderer.AddViewProp(actor)


    def init_UI(self):
        # Main widget
        main_widget = QWidget()
        self.setCentralWidget(main_widget)

        # Create main layout
        self.main_layout = QHBoxLayout()
        main_widget.setLayout(self.main_layout)
        self.splitter = QSplitter(QtCore.Qt.Vertical)
        self.main_layout.addWidget(self.splitter)

        self.add_slider_widget()

        self.topLayout = QHBoxLayout()
        self.top_widget = QWidget()
        self.top_widget.setLayout(self.topLayout)
        self.splitter.addWidget(self.top_widget)

        self.add_table_widget()
        self.add_plotters()
        self.add_label_and_button()

        self.energy_plot_frame_layout = QVBoxLayout()
        self.energy_plot_layout()

        self.energy_plotWidget = QWidget()
        self.energy_plotWidget.setLayout(self.energy_plot_frame_layout)
        self.splitter.addWidget(self.energy_plotWidget)

        self.add_start_end_structures()
        self.add_intermediate_structures()

        self.add_plane(self.plane_slider_widget.value())

        self.add_numbers()
        self.add_modify_menu()
        self.add_lobster_analysis()

        # Set main window properties
        self.setWindowTitle(f"NEBviewer v0.0.1 {os.getcwd()}")
        self.resize(1600, 800)

    def add_lobster_analysis(self):
        self.lobster_menu = self.menuBar().addMenu("LOBSTER")
        self.icohp_matrix_action = self.lobster_menu.addAction("ICOHP matrices for all images")
        self.icohp_matrix_action.triggered.connect(self.open_icohp_matrix_viewer)
        available = any(
            os.path.isfile(os.path.join(self.dir, image, "ICOHPLIST.lobster"))
            for image in self.neb.neb_dirs
        )
        self.icohp_matrix_action.setEnabled(available)
        if not available:
            self.icohp_matrix_action.setToolTip("No ICOHPLIST.lobster files in the NEB image directories")

    def open_icohp_matrix_viewer(self):
        from lobster.neb_icohp_viewer import NebIcohpMatrixViewer

        if self.icohp_matrix_viewer_window is None:
            self.icohp_matrix_viewer_window = NebIcohpMatrixViewer(
                self.dir, image_dirs=self.neb.neb_dirs, neb_window=self,
            )
        self.icohp_matrix_viewer_window.refresh_structure_highlight()
        self.icohp_matrix_viewer_window.show()
        self.icohp_matrix_viewer_window.raise_()
        self.icohp_matrix_viewer_window.activateWindow()

    def closeEvent(self, event):
        if self.planes_dialog is not None:
            self.planes_dialog.close()
        if self.icohp_matrix_viewer_window is not None:
            self.icohp_matrix_viewer_window.close()
        super().closeEvent(event)

    def add_slider_widget(self):
        step_counts = [len(steps) for steps in self.neb.neb_positions]
        if len(set(step_counts)) > 1:
            counts = ", ".join(f"{image}: {count}" for image, count in
                               zip(self.neb.neb_dirs[1:-1], step_counts))
            print(f"Warning: NEB images have different numbers of geometric steps ({counts}). "
                  "Each image will remain at its final step when the slider goes beyond it.")
        self.geo_slider = QSlider()
        self.geo_slider.setOrientation(QtCore.Qt.Horizontal)
        self.geo_slider.setMinimum(0)
        self.geo_slider.setMaximum(max(step_counts, default=1) - 1)
        self.geo_slider.setValue(1)
        self.geo_slider.valueChanged.connect(self.update_chart)
        self.geo_slider.valueChanged.connect(self.update_intermediate_structures)
        self.geo_slider.valueChanged.connect(self.update_slider_label)
        self.geo_slider.valueChanged.connect(self.update_table)
        self.geo_slider.valueChanged.connect(self.set_Eakt_label)
        self.sliderLayout = QHBoxLayout()

        self.slider_count_label = QLabel()
        self.slider_count_label.setText(f"Steps: {self.geo_slider.value()}")

        self.start_geometry_button = QPushButton()
        self.start_geometry_button.setIcon(QIcon(os.path.join(self.icon_path, "start.png")))
        self.start_geometry_button.setFixedWidth(30)
        self.start_geometry_button.clicked.connect(self.start_geometry)

        self.back_geometry_button = QPushButton()
        self.back_geometry_button.setIcon(QIcon(os.path.join(self.icon_path, "back.png")))
        self.back_geometry_button.setFixedWidth(30)
        self.back_geometry_button.clicked.connect(self.back_geometry)

        self.next_geometry_button = QPushButton()
        self.next_geometry_button.setIcon(QIcon(os.path.join(self.icon_path, "next.png")))
        self.next_geometry_button.setFixedWidth(30)
        self.next_geometry_button.clicked.connect(self.next_geometry)

        self.end_geometry_button = QPushButton()
        self.end_geometry_button.setIcon(QIcon(os.path.join(self.icon_path, "end.png")))
        self.end_geometry_button.setFixedWidth(30)
        self.end_geometry_button.clicked.connect(self.end_geometry)

        self.sliderLayout.addWidget(self.slider_count_label)
        self.sliderLayout.addWidget(self.geo_slider)
        self.sliderLayout.addWidget(self.start_geometry_button)
        self.sliderLayout.addWidget(self.back_geometry_button)
        self.sliderLayout.addWidget(self.next_geometry_button)
        self.sliderLayout.addWidget(self.end_geometry_button)
        slider_widget=QWidget()
        slider_widget.setLayout(self.sliderLayout)

        self.splitter.addWidget(slider_widget)

    def start_geometry(self):
        self.geo_slider.setValue(self.geo_slider.minimum())

    def back_geometry(self):
        self.geo_slider.setValue(self.geo_slider.value() - self.geo_slider.singleStep())

    def next_geometry(self):
        self.geo_slider.setValue(self.geo_slider.value() + self.geo_slider.singleStep())

    def end_geometry(self):
        self.geo_slider.setValue(self.geo_slider.maximum())

    def _image_step(self, image_index, values=None):
        """Use each image's final step after its trajectory ends."""
        step = min(self.geo_slider.value(), len(self.neb.neb_positions[image_index]) - 1)
        if values is not None:
            step = min(step, len(values) - 1)
        return step

    def add_plotters(self):
        self.plotters = []
        self.widget = QVTKRenderWindowInteractor() # maybe add parent
        self.topLayout.addWidget(self.widget)
        style = vtkInteractorStyleTrackballCamera()
        interactor = self.widget.GetRenderWindow().GetInteractor()
        interactor.SetInteractorStyle(style)

        x = list(np.linspace(0, 1, len(self.neb.neb_dirs)+1))
        for i in range(len(self.neb.neb_dirs)):
            ren = vtkRenderer()
            ren.SetViewport(x[i], 0, x[i + 1], 1)
            ren.SetBackground(colors.GetColor3d("White"))

            self.camera = vtkCamera()
            self.camera.SetPosition(0, -50, 0)  # Position on the x-axis
            self.camera.SetFocalPoint(5, 5,5)  # Look towards the origin
            self.camera.SetViewUp(0, 0, 1)  # z-axis is up
            self.camera.SetParallelProjection(1)
            self.camera.SetParallelScale(14)

            ren.SetActiveCamera(self.camera)
            ren.ResetCamera()

            self.widget.GetRenderWindow().AddRenderer(ren)

            border_color = 'Black'
            border_width = 5.0
            if i==0:
                left_border = True
            else:
                left_border = False
            borders = [True, left_border, True, True]
            self.viewport_border(ren, borders, border_color, border_width)
            if i == 1:
                areaPicker = vtkAreaPicker()
                style = vtkInteractorStyleRubberBandPick()
                interactor.SetInteractorStyle(style)
                interactor.SetPicker(areaPicker)
                areaPicker.AddObserver("EndPickEvent", self.end_pick)

            self.plotters.append(ren)

        self.last_renderer = None
        interactor.AddObserver("LeftButtonPressEvent", self.on_left_click)

        self.widget.Initialize()
        self.widget.GetRenderWindow().Render()
        self.widget.Start()

        self.add_plane_slider()
        self.topLayout.addWidget(self.plane_slider_widget)

    def point_in_frustum(self, frustum, point):
        """Check if a point is inside the frustum using vtkPlanes."""
        return frustum.EvaluateFunction(point) <= 0.0


    def end_pick(self, caller, event):

        """Callback: select actors whose center is inside the frustum."""

        selector = caller
        planes = selector.GetFrustum()

        newly_selected = []

        print("\nActors with center inside frustum:")
        for actor in self.actors:
            bounds = actor.GetBounds()
            center = [(bounds[0] + bounds[1]) / 2,
                      (bounds[2] + bounds[3]) / 2,
                      (bounds[4] + bounds[5]) / 2]

            if self.point_in_frustum(planes, center):
                print(f"  * {actor.GetClassName()} (ID: {id(actor)})")
                newly_selected.append(actor)

        if not newly_selected:
            print("  None selected. Resetting all.")
            # Reset all
            for actor in self.actors:
                actor.GetProperty().SetColor(*self.original_colors[actor])
            self.selected_actors.clear()

        else:
            for actor in newly_selected:
                if actor in self.selected_actors:
                    # Deselect it
                    actor.GetProperty().SetColor(*self.original_colors[actor])
                    self.selected_actors.remove(actor)
                else:
                    # Select it
                    actor.GetProperty().SetColor(1.0, 1.0, 0.0)  # Yellow
                    self.selected_actors.append(actor)

        self.widget.GetRenderWindow().Render()

    def on_left_click(self, obj, event):
        # Get the position of the mouse click
        x, y = self.widget.GetRenderWindow().GetInteractor().GetEventPosition()

        # Find the renderer at the clicked position
        renderer = self.widget.GetRenderWindow().GetInteractor().FindPokedRenderer(x, y)

        # If a renderer is clicked, update highlighting
        if renderer:
            # Reset the previous renderer's background color
            if self.last_renderer:
                self.last_renderer.SetBackground((1,1,1))

            # Set the new renderer's background to the highlight color
            renderer.SetBackground((1.0, 1.0, 0.8) )

            # Store the current renderer as the last clicked renderer
            self.last_renderer = renderer

            # Render the window to update the colors
            self.widget.GetRenderWindow().Render()

    def add_table_widget(self):
        self.mag_table_widget = QTableWidget()
        self.splitter.addWidget(self.mag_table_widget)
        self._populate_mag_table(init=True)

    def update_table(self):
        self._populate_mag_table(init=False)

    def _populate_mag_table(self, init=False):
        num_atoms = len(self.selected_actors)
        columns_count = 2 * len(self.neb.neb_dirs)
        rows_count = num_atoms + 1

        self.mag_table_widget.setColumnCount(columns_count)
        self.mag_table_widget.setRowCount(rows_count)

        for i in range(columns_count):
            self.mag_table_widget.horizontalHeader().setSectionResizeMode(i, QHeaderView.Stretch)

        rows = ["mag:"]
        indices = []

        for actor in self.selected_actors:
            idx = self.actors.index(actor)
            atom = self.neb.data.atoms_symb_and_num[idx]
            rows.append(f"{atom}:")
            indices.append(idx)

        self.indices = indices

        # Display row headers
        for column in range(0, columns_count, 2):
            for row, item in enumerate(rows):
                self.mag_table_widget.setItem(row, column, QTableWidgetItem(item))

        # Fetch magnetizations
        mags = []
        total_mag = []

        try:
            start_mag = [self.neb.start_stop_magnetizations[0][i] for i in self.indices]
        except IndexError:
            if init:
                input_indices = input("Write indices of atoms to show separated by commas: ")
                self.indices = tuple(int(x) for x in input_indices.split(','))
                start_mag = [self.neb.start_stop_magnetizations[0][i] for i in self.indices]
            else:
                return

        mags.append(start_mag)
        total_mag.append(sum(self.neb.start_stop_magnetizations[0]))

        num_middle = int(columns_count / 2 - 2)
        for i in range(num_middle):
            steps = self.neb.neb_magnetizations[i]
            val = self._image_step(i, steps)
            mid_mag = [steps[val][j] for j in self.indices]
            mags.append(mid_mag)
            total_mag.append(sum(steps[val]))

        end_mag = [self.neb.start_stop_magnetizations[1][i] for i in self.indices]
        mags.append(end_mag)
        total_mag.append(sum(self.neb.start_stop_magnetizations[1]))

        # Fill in magnetization values
        for column in range(1, columns_count, 2):
            col = (column - 1) // 2
            self.mag_table_widget.setItem(0, column, QTableWidgetItem(f"{total_mag[col]:.2f}"))
            for row, mag in enumerate(mags[col]):
                self.mag_table_widget.setItem(row + 1, column, QTableWidgetItem(str(mag)))

        self.mag_table_widget.resizeRowsToContents()

    def add_plane_slider(self):
        self.plane_slider_widget = QSlider()
        self.plane_slider_widget.setMinimum(-1)
        self.plane_slider_widget.setMaximum(100)

        self.plane_slider_widget.setValue(38)
        self.plane_slider_widget.valueChanged.connect(self.all_planes_position)

        return self.plane_slider_widget


    def add_label_and_button(self):
        self.label_and_btn_widget = QWidget()
        self.label_layout = QHBoxLayout()

        self.label = QLabel()
        self.button = QPushButton("copy view from 1st window")
        self.button.clicked.connect(self.copy_view)
        self.print_data_button = QPushButton("Print data")
        self.print_data_button.clicked.connect(self.print_data)
        self.get_selected_actors_btn = QPushButton("Get the selected actors data")
        self.get_selected_actors_btn.clicked.connect(self.create_table_from_selected_actors)

        self.actors_numbers_checkbox = QCheckBox()
        self.actors_numbers_checkbox.setChecked(False)
        self.actors_numbers_checkbox.clicked.connect(self.toggle_numbers)

        self.Eakt_label = QLabel()
        self.set_Eakt_label()
        self.label_layout.addWidget(self.label)
        self.label_layout.addWidget(self.Eakt_label)
        self.label_layout.addWidget(self.actors_numbers_checkbox)
        self.label_layout.addWidget(self.get_selected_actors_btn)
        self.label_layout.addWidget(self.button)
        self.label_layout.addWidget(self.print_data_button)

        self.label_and_btn_widget.setLayout(self.label_layout)
        self.splitter.addWidget(self.label_and_btn_widget)

    def copy_view(self):
        renderer = self.last_renderer
        original_camera = renderer.GetActiveCamera()
        for render in self.plotters:
            if render is not renderer:
                new_camera = render.GetActiveCamera()
                new_camera.SetPosition(original_camera.GetPosition())
                new_camera.SetFocalPoint(original_camera.GetFocalPoint())
                new_camera.SetViewUp(original_camera.GetViewUp())
                new_camera.SetClippingRange(original_camera.GetClippingRange())
                new_camera.SetParallelScale(original_camera.GetParallelScale())
                new_camera.SetViewAngle(original_camera.GetViewAngle())
                render.ResetCameraClippingRange()
        self.widget.GetRenderWindow().Render()

    def energy_plot_layout(self):
        self.graphics_layout_widget = pg.GraphicsLayoutWidget()
        self.energy_plot_widget = self.graphics_layout_widget.addPlot(row=0)
        self.energy_plot_widget.setAutoVisible(y=True)

        my_font = QFont("Times", 15, QFont.Bold)
        self.energy_plot_widget.setLabel('bottom', "image")
        self.energy_plot_widget.setLabel('left', "energy")

        # Set your custom font for both axes
        self.energy_plot_widget.getAxis("bottom").label.setFont(my_font)
        self.energy_plot_widget.getAxis("left").label.setFont(my_font)
        self.energy_plot_widget.getAxis("bottom").setTickFont(my_font)
        self.energy_plot_widget.getAxis("left").setTickFont(my_font)

        self.vLine = pg.InfiniteLine(angle=90, movable=False)
        self.hLine = pg.InfiniteLine(angle=0, movable=False)
        self.energy_plot_widget.addItem(self.vLine, ignoreBounds=True)
        self.energy_plot_widget.addItem(self.hLine, ignoreBounds=True)

        self.vb = self.energy_plot_widget.vb

        self.update_chart()
        self.energy_plot_widget.scene().sigMouseMoved.connect(self.mouseMoved)
        x, y = self.update_energy_data()
        self.energy_plot_widget.plot(x,y)
        self.energy_plot_frame_layout.addWidget(self.graphics_layout_widget)

    def mouseMoved(self, evt):
        pos = evt
        if self.energy_plot_widget.sceneBoundingRect().contains(pos):
            mousePoint = self.vb.mapSceneToView(pos)
            index = int(mousePoint.x())
            if index > 0 and index < len(self.update_energy_data()[0]):
                self.label.setText(
                    "<span style='font-size: 12pt'>x=%0.1f,   <span style='color: red'>y1=%1f</span>" % (
                    mousePoint.x(), mousePoint.y()))
            self.vLine.setPos(mousePoint.x())
            self.hLine.setPos(mousePoint.y())

    def update_energy_data(self):
        x = list(range(1, len(self.neb.neb_dirs) + 1))
        y = []
        y.append(self.neb.start_stop_energies[0])
        for i in range(len(self.neb.neb_energies)):
            lst = self.neb.neb_energies[i]
            y.append(lst[self._image_step(i, lst)])
        y.append(self.neb.start_stop_energies[1])
        y = [item for sublist in y for item in (sublist if isinstance(sublist, list) else [sublist])]
        return x, y

    def print_data(self):
        x, y = self.update_energy_data()
        print("\n".join([str(n) for n in y]))

    def create_table_from_selected_actors(self):
        self.update_table()

    def add_numbers(self):
        indices = []
        self.symbol_actors = []

        def create_label(text, position):
            label = vtk.vtkBillboardTextActor3D()
            label.SetInput(text)
            label.SetPosition(*position)
            label.GetTextProperty().SetFontSize(30)
            label.GetTextProperty().SetColor(0,0,0)
            label.ForceOpaqueOn()
            label.GetTextProperty().SetBold(1)
            return label

        for actor, symbol in zip(self.actors, self.neb.data.atoms_symb_and_num):
            bounds = actor.GetBounds()
            center = [(bounds[0] + bounds[1]) / 2,
                      (bounds[2] + bounds[3]) / 2,
                      (bounds[4] + bounds[5]) / 2 + 0.3]
            idx = self.actors.index(actor)
            indices.append(idx)
            label = create_label(symbol, center)
            label.SetVisibility(False)
            self.plotters[0].AddActor(label)
            self.symbol_actors.append(label)

    def toggle_numbers(self):
        indices = []
        for actor in self.selected_actors:
            idx = self.actors.index(actor)
            indices.append(idx)
        for i, actor in enumerate(self.symbol_actors):
            if i in indices:
                actor.SetVisibility(True)
            else:
                actor.SetVisibility(False)


    def update_chart(self):
        for item in self.energy_plot_widget.listDataItems():
            if isinstance(item, pg.graphicsItems.PlotDataItem.PlotDataItem) or isinstance(item, pg.graphicsItems.ScatterPlotItem.ScatterPlotItem):
                self.energy_plot_widget.removeItem(item)
        x, y = self.update_energy_data()
        self.energy_plot_widget.plot(x, y)
        self.scatter_plot = pg.ScatterPlotItem(size=10, pen=pg.mkPen(None), brush=pg.mkBrush(255, 255, 255, 120))
        self.scatter_plot.addPoints(x=x, y=y)
        self.energy_plot_widget.addItem(self.scatter_plot)


    def update_slider_label(self):
        self.slider_count_label.setText(f"Steps: {self.geo_slider.value()}")

    def add_sphere(self, coord, col, radius, plotter):
        sphereSource = vtkSphereSource()
        sphereSource.SetRadius(radius)
        sphereSource.SetCenter(*coord)
        sphereSource.SetPhiResolution(10)
        sphereSource.SetThetaResolution(10)

        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(sphereSource.GetOutputPort())

        actor = vtkActor()
        actor.SetMapper(mapper)
        color = [x/255 for x in col]
        actor.GetProperty().SetColor(color)

        plotter.AddActor(actor)

        return actor

    def add_modify_menu(self):
        self.modify_menu = self.menuBar().addMenu("Modify")
        self.planes_action = self.modify_menu.addAction("Planes")
        self.planes_action.triggered.connect(self.show_planes_dialog)

    def show_planes_dialog(self):
        if self.planes_dialog is None:
            self.planes_dialog = PlanesDialog(self)
        self.planes_dialog.refresh()
        self.planes_dialog.show()
        self.planes_dialog.raise_()
        self.planes_dialog.activateWindow()

    def _register_plane(self, plane):
        # A shared actor keeps plane geometry and appearance identical in every image.
        self.planes.append(plane)
        for plotter in self.plotters:
            plotter.AddActor(plane.actor)
        self._plane_edited()
        return plane

    def add_plane(self, value):
        """Create the existing horizontal cut-off plane in all image viewports."""
        source = vtkPlaneSource()
        z = self.neb.data.z
        source.SetOrigin(-500, -500, z / 100 * value)
        source.SetPoint1(self.neb.data.x + 500, -500, z / 100 * value)
        source.SetPoint2(-500, self.neb.data.y + 500, z / 100 * value)
        source.Update()
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(source.GetOutputPort())
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(1.0, 1.0, 1.0)
        actor.GetProperty().LightingOff()
        actor.PickableOff()
        return self._register_plane(ScenePlane("Cut-off plane", source, actor, kind="cutoff"))

    def all_planes_position(self, value):
        plane = next((p for p in self.planes if p.kind == "cutoff"), None)
        if plane is not None:
            self.move_plane(plane, np.array([0., 0., self.neb.data.z / 100 * value
                                            - plane.source.GetCenter()[2]]))

    def add_miller_plane(self, hkl):
        number = self._plane_number + 1
        plane = miller_plane(hkl, self.neb.data.unit_cell_vectors,
                             f"Plane {number} ({' '.join(str(i) for i in hkl)})")
        self._plane_number = number
        return self._register_plane(plane)

    def remove_plane(self, plane):
        self.planes.remove(plane)
        for plotter in self.plotters:
            plotter.RemoveActor(plane.actor)
        self._plane_edited()

    def set_plane_visibility(self, plane, visible):
        plane.actor.SetVisibility(visible)
        self._plane_edited()

    def set_plane_color(self, plane, color):
        plane.actor.GetProperty().SetColor(*color)
        self._plane_edited()

    def set_plane_transparency(self, plane, value):
        plane.actor.GetProperty().SetOpacity(1.0 - value / 100.0)
        self._plane_edited()

    def move_plane(self, plane, displacement):
        plane.move(displacement)
        if plane.kind == "cutoff" and self.neb.data.z:
            value = int(round(plane.source.GetCenter()[2] / self.neb.data.z * 100))
            slider = self.plane_slider_widget
            blocker = QtCore.QSignalBlocker(slider)
            slider.setRange(min(slider.minimum(), value), max(slider.maximum(), value))
            slider.setValue(value)
            del blocker
        self._plane_edited()

    def rotate_plane(self, plane, axis, angle):
        plane.rotate(axis, angle)
        self._plane_edited()

    def _plane_edited(self):
        self.planes_changed.emit()
        for plotter in self.plotters:
            plotter.ResetCameraClippingRange()
        self.widget.GetRenderWindow().Render()

    def add_bonds(self, coordinates, plotter):
        """
        render bonds as lines. First calculate all pairs, which distance is less than threshold,
        and then uses vtkLine to create a bond. For unknown reason, function doesn't work with
        connect signal when self.bond_threshold is passed as argument, so it has to be implemen-
        ted in this module. So does all functions which depend on slider/checkbox variables
        """
        self.bond_threshold = 2.3
        bond_threshold = self.bond_threshold
        geometry_slider_value = self.geo_slider.value()
        coord_pairs = []
        actors = []

        # Calculate pairwise distances
        distances = squareform(pdist(coordinates))

        # Get the upper triangular part of the distances matrix
        upper_triangle = np.triu(distances, k=1)

        # Find pairs with distance less than threshold (excluding distances between the same point pairs)
        pairs = np.argwhere((upper_triangle < bond_threshold) & (upper_triangle > 0))
        colors = vtkNamedColors()
        for pair in pairs:
            point1, point2 = pair
            coord1 = coordinates[point1]
            coord2 = coordinates[point2]
            coord_pairs.append([coord1, coord2])
        for pair in coord_pairs:
            if True:  # self.master_bond_visibility == 2:
                line_source = vtkLineSource()
                line_source.SetPoint1(pair[0])
                line_source.SetPoint2(pair[1])
                mapper = vtkPolyDataMapper()
                mapper.SetInputConnection(line_source.GetOutputPort())
                actor = vtkActor()
                actor.SetMapper(mapper)
                actor.GetProperty().SetLineWidth(5)
                actor.GetProperty().SetColor(colors.GetColor3d('Black'))

                plotter.AddActor(actor)
                actors.append(actor)
        return actors

    def add_structure(self, coordinates, plotter, append_actors=False):
        actors = []
        for idx, coord in enumerate(coordinates):
            color = self.atom_colors[idx]
            actor = self.add_sphere(coord, color, 0.5, plotter)
            actors.append(actor)
            if append_actors:
                self.actors.append(actor)
                self.original_colors[actor] = [x/255 for x in color]
        return actors

    def find_bond_length(self, coord1, coord2):
        A = np.array([coord1[0], coord1[1], coord1[2]])
        B = np.array([coord2[0], coord2[1], coord2[2]])
        bond_length = np.linalg.norm(B-A)
        return bond_length

    def update_bond_lengths(self):
        images = len(self.neb.neb_dirs)
        coordinates = self.neb.neb_positions
        image_coordinates = []
        bond_lengths = []
        co1 = self.indices[0]
        co2 = self.indices[1]
        o1 = self.indices[2]
        o2 = self.indices[3]

        for i, image in enumerate(coordinates):
            image_coordinates.append(image[self._image_step(i)])
        for i in range(0, images-2): # loop for plotters
            coords = image_coordinates[i]
            co18o71 = self.find_bond_length(coords[co1], coords[o1])
            co25o72 = self.find_bond_length(coords[co2], coords[o2])
            o71o72 = self.find_bond_length(coords[o1], coords[o2])
            bond_lengths.append([co18o71, co25o72, o71o72])
        return bond_lengths

    def get_start_stop_bond_length(self):
        bond_lengths = []
        coordinates = self.neb.start_stop_positions
        co1 = self.indices[0]
        co2 = self.indices[1]
        o1 = self.indices[2]
        o2 = self.indices[3]
        for i in range(2):
            coords = coordinates[i]
            co18o71 = self.find_bond_length(coords[co1], coords[o1])
            co25o72 = self.find_bond_length(coords[co2], coords[o2])
            o71o72 = self.find_bond_length(coords[o1], coords[o2])
            bond_lengths.append([co18o71, co25o72, o71o72])
        return bond_lengths

    def add_start_end_structures(self):
        plotter1 = self.plotters[0]
        plotter_last = self.plotters[-1]
        start_pos = self.neb.start_stop_positions[0]
        stop_pos = self.neb.start_stop_positions[1]

        self.add_structure(start_pos, plotter1, append_actors=True)
        self.add_bonds(start_pos, plotter1)
        self.add_structure(stop_pos, plotter_last)
        self.add_bonds(stop_pos, plotter_last)

    def add_intermediate_structures(self):
        self._intermediate_structure_actors = [[] for _ in self.neb.neb_positions]
        self._rendered_steps = [None for _ in self.neb.neb_positions]
        self.update_intermediate_structures()

    def update_intermediate_structures(self):
        changed = False
        for i, steps in enumerate(self.neb.neb_positions):
            step = self._image_step(i)
            if self._rendered_steps[i] == step:
                continue
            plotter = self.plotters[i+1]
            # Keep planes and analysis highlights when replacing structure actors.
            for actor in self._intermediate_structure_actors[i]:
                plotter.RemoveActor(actor)
            coords = steps[step]
            self._intermediate_structure_actors[i] = (
                self.add_structure(coords, plotter) + self.add_bonds(coords, plotter))
            self._rendered_steps[i] = step
            changed = True
        if changed:
            self.widget.GetRenderWindow().Render()

    def set_Eakt_label(self):
        x, y = self.update_energy_data()
        start = y[0]
        stop = stop = y[-1]
        max = np.max(y)
        eakt_right = max - start
        eakt_left = max - stop
        self.Eakt_label.setText(
            f"Eakt --> : {eakt_right:.2f},  Eakt <-- : {eakt_left:.2f}"
        )
        my_font = QFont("Calibri", 18, QFont.Bold)
        self.Eakt_label.setFont(my_font)



if __name__ == "__main__":
    dir = "D:\\syncme\\modelowanie DFT\\co3o4_new_new\\9.deep_o2_reduction\\5.newest_after_statistics\\2.NEB\\1.2ominus_o2ads\\3.NEB\\4.again_with_converged_wavecars\\3.dummy"

    app = QApplication(sys.argv)

    #app.setStyleSheet(STYLE_SHEET.py)
    window = NebWindow()
    window.show()
    #sys.exit(app.exec_())
    app.exec_()
    print('done')

