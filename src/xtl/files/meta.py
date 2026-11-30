import abc
from pathlib import Path
from typing import Any, ClassVar, Generic, TypeVar

from typing_extensions import Self

from xtl_core.system.compatibility.py310 import StrEnum


# Type variables for generic typing
FileTypeEnum = TypeVar('FileTypeEnum', bound=StrEnum)
DataType = TypeVar('DataType')
FileContainerType = TypeVar('FileContainerType', bound='FileContainer')


class FileContainer(abc.ABC, Generic[FileTypeEnum, DataType]):
    """
    Base class for wrapping files with a specific type and providing a reader/writer interface.

    Readers need to implement ``sniff()`` and ``read()``, while writers need to implement ``_write()``.
    """

    file_type: FileTypeEnum
    """Type of the file, defined by an enum"""

    def __init__(self, file: str | Path):
        """
        Initialize the file container with the given file.
        """
        self._filename = Path(file)
        if not self._filename.exists():
            raise FileNotFoundError(f'File not found: {self._filename}')

    @property
    def file(self) -> Path:
        """Path to the file."""
        return self._filename

    @staticmethod
    def sniff(file: str | Path) -> bool:
        """
        Check if the provided file is of the expected type. Formats with a reader must
        implement this.

        :param file: Path to the file
        :return: True if the file can be read by this container, False otherwise
        """
        raise NotImplementedError

    def read(self) -> DataType:
        """
        Read the file and return the data.

        :raises NotImplementedError: If the format has no reader
        """
        raise NotImplementedError(f'{type(self).__name__} cannot read files')

    @classmethod
    def write(cls, data: DataType, file: str | Path, *, metadata: Any = None, overwrite: bool = False) -> Self:
        """
        Write the data to a file of this format.

        :param data: Data to write
        :param file: Path to the file
        :param metadata: Metadata for the file on top of the data's own; what it accepts
            is up to the format
        :param overwrite: Replace the file if it exists
        :return: The written file
        :raises NotImplementedError: If the format has no writer
        :raises FileExistsError: If the file exists and ``overwrite`` is False
        """
        if not cls.can_write():
            raise NotImplementedError(f'{cls.__name__} cannot write files')
        file = Path(file)
        if file.exists() and not overwrite:
            raise FileExistsError(f'File already exists: {file}')
        cls._write(data, file, metadata=metadata)
        return cls(file)

    @classmethod
    def _write(cls, data: DataType, file: Path, *, metadata: Any = None) -> None:
        """
        Write the data to the file. Formats with a writer implement this; ``write()``
        has checked the path already.
        """
        raise NotImplementedError

    @classmethod
    def can_read(cls) -> bool:
        """Whether the format has a reader."""
        return cls.read is not FileContainer.read

    @classmethod
    def can_write(cls) -> bool:
        """Whether the format has a writer."""
        return cls._write.__func__ is not FileContainer._write.__func__


def _same_class(a: type, b: type) -> bool:
    return (a.__module__, a.__qualname__) == (b.__module__, b.__qualname__)


class FileFormatMeta(abc.ABCMeta, Generic[FileContainerType, FileTypeEnum, DataType]):
    """
    A generic metaclass for registering file formats that also provides a shared
    interface for reading and writing files based on their type, extension and content.

    Each family of formats (e.g. 1D scattering files) subclasses this with its own
    ``extensions`` and ``base_class``. All families register in one registry, so the
    methods called on ``FileFormatMeta`` itself work with every file type xtl knows.

    :type FileContainerType: The type of the file format class must be a subclass of
        FileContainer[FileTypeEnum, DataType]
    :type FileTypeEnum: Enum class defining the file types
    :type DataType: The type of data read and written by the file formats
    """

    registry: ClassVar[dict[type[StrEnum], dict[StrEnum, list[type[FileContainer]]]]] = {}
    """Registry of all file formats, by enum class and then file type"""

    families: ClassVar[dict[type[StrEnum], 'type[FileFormatMeta]']] = {}
    """The metaclass of each family of file formats, by its enum class"""

    # To be set by the subclasses
    extensions: dict[FileTypeEnum, list[str]] = {}
    """Mapping of file types to their known file extensions"""

    base_class: type[FileContainerType] = None
    """Base class that all file formats must inherit from."""

    def __new__(mcs, name, bases, namespace):
        """
        Create a new class with the given name, bases, and namespace.
        This method validates the class definition and registers it in the registry.

        :param name: Name of the class
        :param bases: Tuple of base classes
        :param namespace: Dictionary containing class attributes
        :raises TypeError: If the class does not meet the requirements
        :return: The newly created class
        """
        # All families share the registry of this class
        for attr in ('registry', 'families'):
            if attr in vars(mcs):
                raise TypeError(f'Metaclass {mcs.__name__} must not define {attr!r}: it is shared by all families')

        # Ensure metaclass has defined extensions and base_class
        if not mcs.extensions:
            raise TypeError(
                f"Metaclass {mcs.__name__} must define at least one file type in file types in 'extensions'"
            )
        if not mcs.base_class:
            raise TypeError(f"Metaclass {mcs.__name__} must define a base class in 'base_class'")

        cls = super().__new__(mcs, name, bases, namespace)

        # Skip validation for the base class itself
        if name == mcs.base_class.__name__ if mcs.base_class else None:
            return cls

        # Check if the class inherits from the base class
        if not issubclass(cls, mcs.base_class):
            raise TypeError(f'Class {cls.__name__} must inherit from {mcs.base_class.__name__}')

        # Skip abstract classes
        if abc.ABC in bases:
            return cls
        elif hasattr(cls, '__abstractmethods__') and cls.__abstractmethods__:
            return cls

        # Validate the file_type attribute; a subclass of a format may inherit it
        if not hasattr(cls, 'file_type'):
            raise TypeError(f"Class {cls.__name__} must define a 'file_type' attribute")

        # Get the expected type from the first key in extensions
        expected_type = mcs._enum()
        if not isinstance(cls.file_type, expected_type):
            raise TypeError(
                f"Class {cls.__name__} must define a 'file_type' attribute of type {expected_type.__name__}"
            )

        # Check the reader and the writer
        if not (cls.can_read() or cls.can_write()):
            raise TypeError(f'Class {cls.__name__} must implement a reader (read()), a writer (_write()) or both')
        if cls.can_read() and cls.sniff is FileContainer.sniff:
            raise TypeError(f'Class {cls.__name__} has a reader, so it must implement sniff()')

        # One family per enum class
        family = FileFormatMeta.families.setdefault(expected_type, mcs)
        if family is not mcs:
            raise TypeError(f'File types {expected_type.__name__} belong to {family.__name__}, not {mcs.__name__}')

        # Register the class; a class defined again (e.g. its module reloaded) takes the old
        #  one's place, so the order of registration (which writer is the default) holds
        formats = FileFormatMeta.registry.setdefault(expected_type, {}).setdefault(cls.file_type, [])
        for i, f in enumerate(formats):
            if _same_class(f, cls):
                formats[i] = cls
                break
        else:
            formats.append(cls)

        return cls

    @classmethod
    def _enum(cls) -> type[StrEnum]:
        """The enum class of the family's file types."""
        return type(next(iter(cls.extensions)))

    @classmethod
    def _extensions(cls) -> list[tuple[StrEnum, list[str]]]:
        """
        File types and their extensions: the family's, or every family's when called on
        ``FileFormatMeta`` (a list, since file types of two families may be equal).
        """
        if cls is FileFormatMeta:
            return [item for family in FileFormatMeta.families.values() for item in family.extensions.items()]
        return list(cls.extensions.items())

    @classmethod
    def _get_file_types(cls, path: str | Path) -> list[FileTypeEnum]:
        """
        Returns a list of possible file types based on the file extension.

        :param path: Path to the file
        :raises ValueError: If the file extension is not supported
        :return: A list of file type enums
        """
        path = Path(path)
        file_types = []
        supported_ext = set()
        for file_type, extensions in cls._extensions():
            for ext in extensions:
                supported_ext.add(ext)
                # More robust check for file extension, e.g., '.tar.gz'
                # NB: by identity, as file types of two families may be equal
                if path.name.endswith(ext) and not any(t is file_type for t in file_types):
                    file_types.append(file_type)
        if file_types:
            return file_types
        raise ValueError(
            f'Unsupported file extension for file: {path}.\nSupported extensions: {", ".join(supported_ext)}'
        )

    @classmethod
    def formats(cls, file_type: StrEnum) -> list[type[FileContainerType]]:
        """
        The file formats registered for a file type, in the order of registration.
        """
        return list(FileFormatMeta.registry.get(type(file_type), {}).get(file_type, []))

    @classmethod
    def readers(cls, file_type: StrEnum) -> list[type[FileContainerType]]:
        """
        The file formats that can read a file type, in the order of registration.
        """
        return [f for f in cls.formats(file_type) if f.can_read()]

    @classmethod
    def writer(cls, file_type: StrEnum) -> type[FileContainerType] | None:
        """
        The default writer of a file type, if any: the first one registered. Other
        writers of the file type are used through their own ``write()``.
        """
        return next((f for f in cls.formats(file_type) if f.can_write()), None)

    @classmethod
    def read_file(cls, path: str | Path) -> DataType:
        """
        Read a file based on its type. A list of possible file types is first determined
        based on the file extension. Then, all registered readers for those file types
        are checked iteratively to find one that can read the file. The first reader
        that can read the file is used to read the data, which are then returned.

        :param path: Path to the file
        :return: Data read from the file
        :raises FileNotFoundError: If the file does not exist or is not a file
        :raises NotImplementedError: If no reader is registered for the file type
        :raises ValueError: If no registered reader can read the file
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f'File not found: {path}')
        if not path.is_file():
            raise FileNotFoundError(f'Path is not a file: {path}')

        # Get a list of potential readers based on the file type
        file_types = cls._get_file_types(path)
        readers = list(dict.fromkeys(r for file_type in file_types for r in cls.readers(file_type)))
        if not readers:
            raise NotImplementedError(f'No reader registered for file type {file_types}')

        # Try to read the file with each registered reader
        for reader_class in readers:
            # Skip readers that fail to sniff the file
            if not reader_class.sniff(path):
                continue
            reader: FileContainerType = reader_class(path)
            return reader.read()
        raise ValueError(f'No registered reader can read the file {path} of type {file_types}')

    @classmethod
    def write_file(
        cls,
        data: DataType,
        path: str | Path,
        *,
        file_type: FileTypeEnum | str | None = None,
        metadata: Any = None,
        overwrite: bool = False,
    ) -> FileContainerType:
        """
        Write data to a file with the default writer (see ``writer()``) of ``file_type`` if
        given, else of the one file type with a writer among those of the file's extension.

        :param data: Data to write
        :param path: Path to the file
        :param file_type: Type of the file; a value of the family's enum is accepted too,
            except on ``FileFormatMeta``
        :param metadata: Metadata for the file, passed to the writer
        :param overwrite: Replace the file if it exists
        :return: The written file
        :raises ValueError: If the extension is not supported, if several file types with
            a writer share it, or if ``file_type`` belongs to another family
        :raises NotImplementedError: If no writer is registered for the file type
        :raises FileExistsError: If the file exists and ``overwrite`` is False
        """
        path = Path(path)
        if file_type is None:
            file_types = [t for t in cls._get_file_types(path) if cls.writer(t)]
            if not file_types:
                raise NotImplementedError(f'No writer registered for the file type of {path}')
            if len(file_types) > 1:
                raise ValueError(
                    f'Several file types can be written to {path}: '
                    f'{", ".join(repr(t) for t in file_types)}; choose one with `file_type`'
                )
            file_type = file_types[0]
        elif cls is not FileFormatMeta:
            if not isinstance(file_type, StrEnum):
                file_type = cls._enum()(file_type)
            elif not isinstance(file_type, cls._enum()):
                raise ValueError(f'File type {file_type!r} is not one of {cls._enum().__name__}')

        writer = cls.writer(file_type)
        if writer is None:
            raise NotImplementedError(f'No writer registered for file type {file_type!r}')
        return writer.write(data, path, metadata=metadata, overwrite=overwrite)
