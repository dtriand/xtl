"""
Some days of the year.
"""

from datetime import date
from enum import IntEnum


class SpecialDate(IntEnum):
    """
    Dates that are the same each year.
    """

    # fmt: off
    NEW_YEAR      =  101
    PI            =  314
    HODGKIN       =  512
    BIRTHDAY      =  523
    YONATH        =  622
    FRANKLIN      =  725
    SCHRODINGER   =  812
    SANGER        =  813
    HALLOWEEN     = 1031
    XRAYS         = 1108
    BRAGG         = 1111
    CHRISTMAS_EVE = 1224
    CHRISTMAS     = 1225
    BOXING_DAY    = 1226
    NEW_YEARS_EVE = 1231
    # fmt: on

    @classmethod
    def find(cls, day: date) -> 'SpecialDate | None':
        """
        The special date that a day is, if any.
        """
        number = 100 * day.month + day.day
        return cls(number) if number in cls._value2member_map_ else None


def is_holiday(day: date) -> bool:
    """
    Whether it is that time of the year.
    """
    return (day.month, day.day) >= (12, 20) or (day.month, day.day) <= (1, 6)
