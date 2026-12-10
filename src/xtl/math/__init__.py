__all__ = ['d_spacing_to_ttheta', 'si_units', 'ttheta_to_d_spacing']

import math

from .crystallography import d_spacing_to_ttheta, ttheta_to_d_spacing


def si_units(value, suffix='', base=1000, digits=None):
    """
    Returns a value formatted with the appropriate SI prefix.

    :param int or float value:
    :param str suffix: unit
    :param int base: system base value
    :param int digits: Digits to round value at
    :return:
    """
    if value == 0:
        return f'{value} {suffix}'
    magnitude = int(math.floor(math.log(value, base)))
    scaled = value / math.pow(base, magnitude)
    if digits is not None:
        scaled = round(scaled, digits)
    if magnitude >= 0:
        if magnitude > 8:  # greater than yotta prefix
            raise NotImplementedError
        prefix = ['', 'K', 'M', 'G', 'T', 'P', 'E', 'Z', 'Y'][magnitude]
    else:
        if magnitude < -8:  # less than yocto prefix
            raise NotImplementedError
        prefix = ['', 'm', '\u03bc', 'n', 'p', 'f', 'a', 'z', 'y'][abs(magnitude)]
    return f'{scaled} {prefix}{suffix}'
