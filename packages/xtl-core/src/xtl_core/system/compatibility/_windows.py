"""
What Python doesn't tell about files on Windows, above all who owns them (``st_uid`` is always 0). It can only be
imported there, so import it where it's needed, after a check of ``OS_WINDOWS``.

Windows identifies users and groups by a SID, *e.g.* ``S-1-5-32-544`` for the group of the administrators.
"""

import ctypes
from ctypes import wintypes
import os
import stat
import sys

# For type checkers, which skip the rest on other systems
assert sys.platform == 'win32'

ADMINISTRATORS = frozenset({'S-1-5-18', 'S-1-5-32-544'})
"""The system itself and the group of the administrators, who have access to everything anyway."""

_READ_CONTROL = 0x20000
_SHARE_ALL = 0x7
_OPEN_EXISTING = 3
# Directories too, and links themselves instead of what they point to
_FLAGS = 0x02000000 | 0x00200000
_INVALID_HANDLE = ctypes.c_void_p(-1).value

_SE_FILE_OBJECT = 1
_OWNER_SECURITY_INFORMATION = 1
_TOKEN_QUERY = 0x8
_TOKEN_USER = 1
_TOKEN_OWNER = 4

_kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
_advapi32 = ctypes.WinDLL('advapi32', use_last_error=True)

_kernel32.CreateFileW.argtypes = [
    wintypes.LPCWSTR,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.LPVOID,
    wintypes.DWORD,
    wintypes.DWORD,
    wintypes.HANDLE,
]
_kernel32.CreateFileW.restype = wintypes.HANDLE
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel32.GetCurrentProcess.restype = wintypes.HANDLE
_kernel32.LocalFree.argtypes = [wintypes.LPVOID]
_kernel32.LocalFree.restype = wintypes.LPVOID
_advapi32.GetSecurityInfo.argtypes = [
    wintypes.HANDLE,
    ctypes.c_int,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.LPVOID),
    wintypes.LPVOID,
    wintypes.LPVOID,
    wintypes.LPVOID,
    ctypes.POINTER(wintypes.LPVOID),
]
_advapi32.GetSecurityInfo.restype = wintypes.DWORD
_advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
_advapi32.GetTokenInformation.argtypes = [
    wintypes.HANDLE,
    ctypes.c_int,
    wintypes.LPVOID,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD),
]
_advapi32.ConvertSidToStringSidW.argtypes = [wintypes.LPVOID, ctypes.POINTER(wintypes.LPVOID)]


def _last_error() -> OSError:
    return ctypes.WinError(ctypes.get_last_error())


def _sid_to_text(sid: int | None) -> str:
    text = wintypes.LPVOID()
    if not _advapi32.ConvertSidToStringSidW(sid, ctypes.byref(text)):
        raise _last_error()
    try:
        return ctypes.wstring_at(text.value or 0)
    finally:
        _kernel32.LocalFree(text)


def get_version() -> str:
    """
    The version of Windows, *e.g.* ``10.0.26300``. Much faster than :func:`platform.version`.
    """
    version = sys.getwindowsversion()
    return f'{version.major}.{version.minor}.{version.build}'


def is_link(path: str | os.PathLike) -> bool:
    """
    Whether a path is a symbolic link or a junction, which Python takes for an ordinary directory.

    :param path: The path.
    :raises OSError: If it doesn't exist.
    """
    return os.lstat(path).st_reparse_tag in (stat.IO_REPARSE_TAG_SYMLINK, stat.IO_REPARSE_TAG_MOUNT_POINT)


def get_owner(path: str | os.PathLike) -> str:
    """
    The SID of the owner of a file or directory. For a link, this is about the link itself.

    :param path: The path.
    :raises OSError: If it doesn't exist, or its owner can't be read.
    """
    handle = _kernel32.CreateFileW(os.fspath(path), _READ_CONTROL, _SHARE_ALL, None, _OPEN_EXISTING, _FLAGS, None)
    if handle == _INVALID_HANDLE:
        raise _last_error()
    try:
        owner, descriptor = wintypes.LPVOID(), wintypes.LPVOID()
        error = _advapi32.GetSecurityInfo(
            handle,
            _SE_FILE_OBJECT,
            _OWNER_SECURITY_INFORMATION,
            ctypes.byref(owner),
            None,
            None,
            None,
            ctypes.byref(descriptor),
        )
        if error:
            raise ctypes.WinError(error)
        try:
            # In the memory of the descriptor
            return _sid_to_text(owner.value)
        finally:
            _kernel32.LocalFree(descriptor)
    finally:
        _kernel32.CloseHandle(handle)


def get_user_sids() -> frozenset[str]:
    """
    The SIDs that own what the current user creates: their own, and in a program that was started as administrator, the
    group of the administrators.

    :raises OSError: If they can't be read.
    """
    token = wintypes.HANDLE()
    if not _advapi32.OpenProcessToken(_kernel32.GetCurrentProcess(), _TOKEN_QUERY, ctypes.byref(token)):
        raise _last_error()
    try:
        sids = set()
        for kind in (_TOKEN_USER, _TOKEN_OWNER):
            size = wintypes.DWORD()
            # Fails, but gives the size
            _advapi32.GetTokenInformation(token, kind, None, 0, ctypes.byref(size))
            buffer = ctypes.create_string_buffer(size.value)
            if not _advapi32.GetTokenInformation(token, kind, buffer, size, ctypes.byref(size)):
                raise _last_error()
            # Both structures start with a pointer to the SID, which is in the buffer too
            sids.add(_sid_to_text(ctypes.c_void_p.from_buffer(buffer).value))
        return frozenset(sids)
    finally:
        _kernel32.CloseHandle(token)
