from xtl.cli.diffraction.correlate.fft import app as fft_app
from xtl.cli.diffraction.correlate.qq import app as qq_app
from xtl.cli.utilities.apps import make_app

app = make_app('correlate', qq_app, fft_app, help='Calculate intensity cross-correlation functions')
