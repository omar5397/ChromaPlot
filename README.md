# ChromaPlot

**A CoreXY pen plotter that turns images into multi-color marker drawings.**

ChromaPlot pairs a Python desktop application with Arduino firmware. Choose the markers you have, preview their paths on a virtual sheet of paper, and run the drawing in simulation or on the plotter. For multi-color drawings, the controller lifts the pen and waits while you change markers.

[Quick start](#quick-start-on-windows) · [First drawing](#first-drawing-in-simulation) · [Hardware](#hardware-and-firmware) · [Tests](#run-the-tests) · [Project structure](#project-structure)

## Quick start on Windows

Use Python 3.12 with Tcl/Tk and the Windows Python launcher. Open PowerShell in the folder containing [requirements.txt](requirements.txt).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\main.py
```

The app opens in **Simulation** mode. You can complete a drawing without an Arduino or a serial port. For later launches, run only the last command.

## First drawing in simulation

Try a small PNG with two solid colors on a white background. This makes it easy to see how the app separates layers and handles the pen change.

1. In **Choose Markers**, enable the two matching colors and check their tip widths.
2. In **Load Image**, select **Colors**, enable **Ignore white paper background**, and open your image. If you change the conversion settings, click **Create Drawing Paths** again.
3. Open **Preview Drawing**. Check that the paths fit the paper and both color layers are enabled. Turn on **Show travel** to see where the pen moves between strokes.
4. Confirm that the header shows **Simulation**. Click **Connect**, then open **Draw & Swap Pens** and select **Start Drawing**.
5. At the marker prompt, choose **Continue** to simulate inserting the next pen. You can also skip that layer or abort the job.

The simulator writes its latest command trace to `logs/latest_simulation_trace.log` when the project folder is writable.

### Choosing a drawing mode

| Mode | Best for | What it does |
| --- | --- | --- |
| Colors | Illustrations and logos | Matches image colors to enabled markers and optionally fills solid regions. |
| Colors with Exact mode | Detailed boundaries | Keeps strokes separate and uses straight drawing moves. Out-of-bounds paths trigger an error. |
| Black & White (edges) | Outlines and sketches | Extracts edges with adjustable sensitivity and optional hatched shading. |

## How a drawing reaches the plotter

```mermaid
flowchart LR
    Image[Input image] --> Layers[Marker layers]
    Palette[Marker palette] --> Layers
    Layers --> Plan[Paths in millimetres]
    Paper[Paper and machine limits] --> Plan
    Plan --> Preview[Drawing preview]
    Preview -->|Start drawing| Controller[G-code controller]
    Controller --> Sim[Simulator]
    Controller -->|USB serial| Board[Arduino]
    Board --> Motors[CoreXY motors and pen servo]
```

The planner orders strokes to reduce pen-up travel. Standard jobs can use lines and circular arcs. The controller streams commands, checks acknowledgements, and manages pause, resume, stop and marker changes. The firmware converts XY steps into motor steps using `A = X − Y` and `B = X + Y`.

## Hardware and firmware

The [firmware](ChromaPlotGRBL/ChromaPlotGRBL.ino) targets a **16 MHz ATmega328P** board with a CNC Shield V3 pin layout. Keep all six Arduino sketch tabs and the [shared header](ChromaPlotGRBL/src/StudentFirmware.h) together.

| Component | Connection |
| --- | --- |
| Motor A, shield X socket | STEP D2, DIR D5 |
| Motor B, shield Y socket | STEP D3, DIR D6 |
| Shared driver enable | D8, active low |
| Pen servo signal | D11 |
| USB serial | 115200 baud |

### Before the first hardware drawing

1. Compare the [machine profile](config/grbl-profile.json) with your plotter **before connecting**. The app applies machine settings on hardware connection. The supplied profile uses 297 × 210 mm travel, 5 steps/mm on each axis and a 250 mm/min maximum rate.
2. If the board needs firmware, open `ChromaPlotGRBL/ChromaPlotGRBL.ino` in the Arduino IDE, select the matching board and port, and upload the sketch. Close the Serial Monitor before connecting from ChromaPlot.
3. Check the paper size and margin in **Settings**. Select **Hardware**, choose the correct COM port and click **Connect**.
4. Check pen clearance and jog direction with small moves. Position the raised pen at the intended work origin and use **Set Drawing Origin**. Verify the available travel before trying **Calibration Pattern**.
5. Review the preview and install the first enabled marker. Start a small drawing and stay with the machine during motion and pen changes.

> **Origin and start position are different.** This firmware does not implement automatic homing (`$H`). **Set Drawing Origin** sets work coordinates to zero at the current position. **Go to Start** moves the raised pen to the configured start and marker-change point.

To calibrate ink colors, use **Generate Calibration Sheet** and **Import Calibration Photo** on the marker page. The application saves a palette backup before applying the measured colors.

## Run the tests

With the virtual environment from the quick start, run the following from the project root.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

The suite covers image conversion, marker matching, path geometry, CoreXY kinematics, G-code generation and controller behavior. Simulator tests check the software workflow. Physical accuracy, pen pressure and marker registration require a real plotter.

## Project structure

| Path | Responsibility |
| --- | --- |
| [src/main.py](src/main.py) | Desktop entry point |
| [src/app/](src/app/) | Tkinter pages, controls and live preview |
| [src/image_processing/](src/image_processing/) | Color matching, edge detection, calibration and vectorization |
| [src/motion_planning/](src/motion_planning/) | Paper bounds, stroke ordering, motion estimates and G-code |
| [src/communication/](src/communication/) | Job controller, serial transport and simulator |
| [src/calibration/](src/calibration/) | Machine profile validation and persistence |
| [config/](config/) | Supplied machine profile and marker palette |
| [ChromaPlotGRBL/](ChromaPlotGRBL/) | Arduino firmware for the plotter |
| [examples/CoreXY_Manual_Test/](examples/CoreXY_Manual_Test/) | Separate motor direction test that requires the AccelStepper library |
| [tests/](tests/) | Automated regression tests |
| [licenses/](licenses/) | Third-party dependency notices |

## Packaging a Windows build

The source tree includes a [PyInstaller specification](src/main.spec). To build a local copy, run the following from the project root after installing the application dependencies.

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller
Set-Location src
..\.venv\Scripts\python.exe -m PyInstaller main.spec
Copy-Item -Path ..\config -Destination .\dist\main -Recurse
Set-Location ..
```

Run `src\dist\main\main.exe`. Distribute the entire `main` folder, including `_internal` and `config`. The source application reads settings from the project root, while the packaged application reads them beside the executable.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Tkinter fails to load | Run `.\.venv\Scripts\python.exe -m tkinter`. If no test window appears, check the Tcl/Tk component of the Python installation. |
| The drawing is upside down | Enable **Flip Y** and regenerate the paths. |
| The drawing exceeds the sheet | Reduce the drawing width or adjust the paper dimensions and margin, then preview again. |
| The serial port is busy | Close other serial applications, refresh the ports and select the board's COM port. |
| A marker change never appears | Verify that at least two enabled layers contain drawable strokes inside the paper area. |
