import math
from pathlib import Path
from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    from pyFAI.detectors import Detector
    from pyFAI.geometry import Geometry

from xtl.cli.utilities.console import attach_console
from xtl.tui.console import ConsoleIO
from xtl_core.containers.tables import Table


app = typer.Typer()


def get_detector_info(detector: 'Detector') -> dict:
    detector_info = {}
    detector_info['Detector name'] = detector.name
    if isinstance(detector.MANUFACTURER, list):
        detector_info['Manufacturer'] = ' '.join(detector.MANUFACTURER)
    else:
        detector_info['Manufacturer'] = detector.MANUFACTURER
    if detector.pixel1 is not None:
        pixel_size = f'{detector.pixel1 * 1e6:.2f}\u00d7{detector.pixel2 * 1e6:.2f}'
    else:
        pixel_size = 'N/A'
    detector_info['Pixel size (h\u00d7v) [\u03bcm]'] = pixel_size
    if detector.shape is not None:
        dimensions = f'{detector.shape[1]}\u00d7{detector.shape[0]}'
    else:
        dimensions = 'N/A'
    detector_info['Dimensions (h\u00d7v) [px]'] = dimensions
    return detector_info


def get_detectors_list() -> dict:
    from pyFAI.detectors import ALL_DETECTORS

    detectors = {}
    for alias, detector in ALL_DETECTORS.items():
        detector = detector()
        if detector.name not in detectors:
            detectors[detector.name] = {'detector': detector, 'aliases': [alias]}
        else:
            detectors[detector.name]['aliases'].append(alias)

    for name in detectors.keys():
        detector = detectors[name]['detector']
        info = get_detector_info(detector)
        info['Aliases'] = ', '.join(detectors[name]['aliases'])
        detectors[name]['info'] = info
    return {k: v['info'] for k, v in detectors.items()}


def get_geometry_info(geometry: 'Geometry') -> dict:
    """
    What is in the .poni file, in the units that the user enters it in.
    """
    return {
        'Detector': geometry.detector.name,
        'Distance [dist in mm]': f'{geometry.dist * 1e3:,.6g}',
        'Point of normal incidence, horizontal [poni2 in px]': f'{geometry.poni2 / geometry.detector.pixel2:.6g}',
        'Point of normal incidence, vertical [poni1 in px]': f'{geometry.poni1 / geometry.detector.pixel1:.6g}',
        'Rotation around horizontal axis [rot2 in \u00b0]': f'{math.degrees(geometry.rot2):.6g}',
        'Rotation around vertical axis [rot1 in \u00b0]': f'{math.degrees(geometry.rot1):.6g}',
        'Rotation around beam axis [rot3 in \u00b0]': f'{math.degrees(geometry.rot3):.6g}',
        'Wavelength [wave in \u212b]': f'{geometry.wavelength * 1e10:.6g}',
    }


@app.command('geometry', help='Create a .poni file for describing detector geometry (interactive)')
@attach_console(verbose=False, debug=False, highlight=False)
def cli_diffraction_geometry(*, console: ConsoleIO):
    # Determine detector
    detector = None
    while detector is None:
        answer = console.ask('Enter detector name (? for list)').lower()
        if answer in ['detector', 'custom']:
            from pyFAI.detectors import Detector

            console.print('Initializing custom detector...')
            pixel1 = console.ask('Enter pixel size (horizontal) [pixel1 in \u03bcm]', type=float, default=50.0)
            pixel2 = console.ask('Enter pixel size (vertical) [pixel2 in \u03bcm]', type=float, default=50.0)
            shape1 = console.ask('Enter number of pixels (horizontal) [shape[1] in px]', type=int, default=1024)
            shape2 = console.ask('Enter number of pixels (vertical) [shape[0] in px]', type=int, default=1024)
            detector = Detector(pixel1=pixel1 / 1e6, pixel2=pixel2 / 1e6, max_shape=(shape2, shape1))
        else:
            from pyFAI.detectors import ALL_DETECTORS

            if answer in ALL_DETECTORS:
                detector: 'Detector' = ALL_DETECTORS[answer]()
                continue

            detector_list = get_detectors_list()
            headers = list(list(detector_list.values())[0].keys())
            table = Table([d.values() for d in detector_list.values()], headers=headers)
            console.print_table(table, title='Available detectors', box=None)
            if answer != '?':
                console.print(f'Unknown detector alias: {answer!r}', style='red')
                console.print('Choose a detector alias from the list above.')
            continue

        console.print_table(Table(get_detector_info(detector).items()), box=None)
        ok = console.confirm('Is this the correct detector?', default=True)
        if not ok:
            detector = None

    # Build Geometry object
    from pyFAI.geometry import Geometry

    geometry = None
    while geometry is None:
        poni2 = console.ask(
            'Enter point of normal incidence along horizontal (x) axis [poni2 in px]', type=float, default=0.0
        )
        poni1 = console.ask(
            'Enter point of normal incidence along vertical (y) axis [poni1 in px]', type=float, default=0.0
        )
        dist = console.ask('Enter sample-detector distance [dist in mm]', type=float, default=100.0)
        rot2 = console.ask(
            'Enter detector rotation around horizontal (x) axis [rot2 in \u00b0]', type=float, default=0.0
        )
        rot1 = console.ask('Enter detector rotation around vertical (y) axis [rot1 in \u00b0]', type=float, default=0.0)
        rot3 = console.ask('Enter detector rotation around beam (z) axis [rot3 in \u00b0]', type=float, default=0.0)
        wavelength = console.ask('Enter wavelength [wave in \u212b]', type=float, default=1.0)

        geometry = Geometry(
            detector=detector,
            poni1=poni1 * detector.pixel1,  # convert to meters
            poni2=poni2 * detector.pixel2,  # convert to meters
            dist=dist / 1000.0,  # convert to meters
            rot1=math.radians(rot1),
            rot2=math.radians(rot2),
            rot3=math.radians(rot3),
            wavelength=wavelength * 1e-10,  # convert to meters
        )

        console.print_table(Table(get_geometry_info(geometry).items()), box=None)
        ok = console.confirm('Is this the correct geometry?', default=True)
        if not ok:
            geometry = None

    # Save Geometry object to a .poni file
    cwd = Path.cwd().expanduser().resolve()
    file = None
    while file is None:
        answer = console.ask('Enter filename for .poni file')
        file = Path(answer)
        if file.parent == '.':
            file = cwd / file
        if file.suffix != '.poni':
            file = file.with_suffix('.poni')
        file = file.resolve()
        if file.exists():
            ok = console.confirm(f'File {file} already exists. Overwrite?', default=False)
            if not ok:
                file = None
                continue
            file.unlink(missing_ok=True)
        geometry.save(file)
        console.print(f'Geometry saved to {file}', style='green')
