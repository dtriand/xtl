import pytest

from xtl_core.errors import XTLCoreError, describe_error


def test_root_is_an_exception():
    assert issubclass(XTLCoreError, Exception)
    assert not issubclass(XTLCoreError, (ValueError, TypeError, OSError))


@pytest.mark.parametrize(
    'error, text',
    [
        (ValueError('Not a number'), 'Not a number'),
        (ValueError(), 'ValueError'),
        (OSError(28, 'No space left', 'file.dat'), 'No space left: file.dat'),
        (OSError('Timed out'), 'Timed out'),
        (OSError(28, 'No space left'), '[Errno 28] No space left'),
    ],
)
def test_describe_error(error, text):
    assert describe_error(error) == text
