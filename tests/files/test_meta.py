import abc
import pytest
from pathlib import Path

from xtl.files.meta import FileContainer, FileFormatMeta
from xtl_core.system.compatibility.py310 import StrEnum


# Test data setup
class TextFileType(StrEnum):
    TXT = 'txt'
    CSV = 'csv'
    JSON = 'json'
    MD = 'md'


class TextData:
    """Simple data container for text files"""

    def __init__(self, content: str):
        self.content = content


class TextFileReader(FileContainer[TextFileType, TextData], abc.ABC):
    """Abstract base class for text file readers"""


# Define metaclass for text file readers
class TextReaderMeta(FileFormatMeta[TextFileReader, TextFileType, TextData]):
    extensions = {
        TextFileType.TXT: ['.txt'],
        TextFileType.CSV: ['.csv'],
        TextFileType.JSON: ['.json'],
        TextFileType.MD: ['.md'],
    }
    base_class = TextFileReader


# Concrete implementations of text file readers
class TxtFileReader(TextFileReader, metaclass=TextReaderMeta):
    file_type = TextFileType.TXT

    @staticmethod
    def sniff(file: str | Path) -> bool:
        # Simple check: extension is .txt
        return str(file).lower().endswith('.txt')

    def read(self) -> TextData:
        with open(self.file, 'r', encoding='utf-8') as f:
            content = f.read()
        return TextData(content)

    @classmethod
    def _write(cls, data: TextData, file: Path, *, metadata=None) -> None:
        header = f'{metadata}\n' if metadata else ''
        file.write_text(header + data.content, encoding='utf-8')


# A format with a writer only
class MdFileWriter(TextFileReader, metaclass=TextReaderMeta):
    file_type = TextFileType.MD

    @classmethod
    def _write(cls, data: TextData, file: Path, *, metadata=None) -> None:
        file.write_text(f'# {data.content}', encoding='utf-8')


class CsvFileReader(TextFileReader, metaclass=TextReaderMeta):
    file_type = TextFileType.CSV

    @staticmethod
    def sniff(file: str | Path) -> bool:
        # Check if file has .csv extension and contains comma-separated values
        if not str(file).lower().endswith('.csv'):
            return False

        with open(file, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
            # Simple heuristic: contains at least one comma
            return ',' in first_line

    def read(self) -> TextData:
        with open(self.file, 'r', encoding='utf-8') as f:
            content = f.read()
        return TextData(content)


class JsonFileReader(TextFileReader, metaclass=TextReaderMeta):
    file_type = TextFileType.JSON

    @staticmethod
    def sniff(file: str | Path) -> bool:
        # Check if file has .json extension and starts with { or [
        if not str(file).lower().endswith('.json'):
            return False

        try:
            with open(file, 'r', encoding='utf-8') as f:
                first_char = f.read(1).strip()
                return first_char in ['{', '[']
        except (OSError, UnicodeDecodeError):
            return False

    def read(self) -> TextData:
        with open(self.file, 'r', encoding='utf-8') as f:
            content = f.read()
        return TextData(content)


# Fixtures for test files
@pytest.fixture
def test_dir(tmp_path):
    """Create a temporary directory with test files"""
    # Create txt file
    txt_file = tmp_path / 'test.txt'
    txt_file.write_text('This is a text file.')

    # Create csv file
    csv_file = tmp_path / 'test.csv'
    csv_file.write_text('column1,column2,column3\nvalue1,value2,value3')

    # Create json file
    json_file = tmp_path / 'test.json'
    json_file.write_text('{"key1": "value1", "key2": "value2"}')

    # Create a file with unsupported extension
    unsupported_file = tmp_path / 'test.unsupported'
    unsupported_file.write_text('This file has an unsupported extension.')

    # Create an invalid json file with .json extension
    invalid_json = tmp_path / 'invalid.json'
    invalid_json.write_text('This is not valid JSON.')

    return tmp_path


# Tests for FileContainer and subclasses
class TestFileContainer:
    def test_init_nonexistent_file(self):
        """Test that FileContainer raises FileNotFoundError for non-existent files"""
        with pytest.raises(FileNotFoundError):
            TxtFileReader('nonexistent_file.txt')

    def test_file_property(self, test_dir):
        """Test that the file property returns a Path object"""
        txt_file = test_dir / 'test.txt'
        reader = TxtFileReader(txt_file)
        assert reader.file == txt_file
        assert isinstance(reader.file, Path)

    def test_can_read_and_write(self):
        assert TxtFileReader.can_read() and TxtFileReader.can_write()
        assert CsvFileReader.can_read() and not CsvFileReader.can_write()
        assert not MdFileWriter.can_read() and MdFileWriter.can_write()

    def test_write(self, tmp_path):
        file = tmp_path / 'out.txt'
        written = TxtFileReader.write(TextData('hello'), file, metadata='title')
        assert isinstance(written, TxtFileReader)
        assert written.file == file
        assert written.read().content == 'title\nhello'

    def test_write_existing_file(self, test_dir):
        file = test_dir / 'test.txt'
        with pytest.raises(FileExistsError):
            TxtFileReader.write(TextData('new'), file)
        assert file.read_text() == 'This is a text file.'

        TxtFileReader.write(TextData('new'), file, overwrite=True)
        assert file.read_text() == 'new'

    def test_write_without_writer(self, tmp_path):
        with pytest.raises(NotImplementedError):
            CsvFileReader.write(TextData('a,b'), tmp_path / 'out.csv')
        assert not (tmp_path / 'out.csv').exists()

    def test_read_without_reader(self, tmp_path):
        writer = MdFileWriter.write(TextData('title'), tmp_path / 'out.md')
        with pytest.raises(NotImplementedError):
            writer.read()


# Tests for FileFormatMeta
class TestFileFormatMeta:
    def test_registry_populated(self):
        """Test that the registry is populated with the correct formats"""
        registry = FileFormatMeta.registry[TextFileType]
        assert TxtFileReader in registry[TextFileType.TXT]
        assert CsvFileReader in registry[TextFileType.CSV]
        assert JsonFileReader in registry[TextFileType.JSON]
        assert MdFileWriter in registry[TextFileType.MD]
        assert FileFormatMeta.families[TextFileType] is TextReaderMeta

    def test_readers_and_writer(self):
        assert TextReaderMeta.readers(TextFileType.CSV) == [CsvFileReader]
        assert TextReaderMeta.writer(TextFileType.CSV) is None
        assert TextReaderMeta.readers(TextFileType.MD) == []
        assert TextReaderMeta.writer(TextFileType.MD) is MdFileWriter

    def test_equal_file_types_of_two_families(self, test_dir):
        """File types of two enums with equal values are kept apart"""

        class OtherFileType(StrEnum):
            TXT = 'txt'

        class OtherFile(FileContainer[OtherFileType, TextData], abc.ABC):
            pass

        class OtherMeta(FileFormatMeta[OtherFile, OtherFileType, TextData]):
            extensions = {OtherFileType.TXT: ['.txt']}
            base_class = OtherFile

        class OtherTxtFile(OtherFile, metaclass=OtherMeta):
            file_type = OtherFileType.TXT

            @staticmethod
            def sniff(file: str | Path) -> bool:
                return False

            def read(self) -> TextData: ...

        assert OtherFileType.TXT == TextFileType.TXT
        assert FileFormatMeta.registry[OtherFileType][OtherFileType.TXT] == [OtherTxtFile]
        assert OtherTxtFile not in FileFormatMeta.registry[TextFileType][TextFileType.TXT]
        assert OtherMeta.readers(OtherFileType.TXT) == [OtherTxtFile]

        # Each family reads its own; FileFormatMeta tries every family
        txt_file = test_dir / 'test.txt'
        with pytest.raises(ValueError):
            OtherMeta.read_file(txt_file)
        types = FileFormatMeta._get_file_types(txt_file)
        assert any(t is TextFileType.TXT for t in types)
        assert any(t is OtherFileType.TXT for t in types)
        assert FileFormatMeta.read_file(txt_file).content == 'This is a text file.'

    def test_family_must_not_define_registry(self):
        class OwnRegistryMeta(FileFormatMeta[TextFileReader, TextFileType, TextData]):
            registry = {}
            extensions = {TextFileType.TXT: ['.txt']}
            base_class = TextFileReader

        with pytest.raises(TypeError, match='registry'):

            class OwnRegistryReader(TextFileReader, metaclass=OwnRegistryMeta):
                file_type = TextFileType.TXT

                @staticmethod
                def sniff(file: str | Path) -> bool: ...

                def read(self) -> TextData: ...

    def test_enum_belongs_to_one_family(self):
        class SecondTextMeta(FileFormatMeta[TextFileReader, TextFileType, TextData]):
            extensions = {TextFileType.TXT: ['.txt']}
            base_class = TextFileReader

        with pytest.raises(TypeError, match='TextReaderMeta'):

            class SecondTxtReader(TextFileReader, metaclass=SecondTextMeta):
                file_type = TextFileType.TXT

                @staticmethod
                def sniff(file: str | Path) -> bool: ...

                def read(self) -> TextData: ...

    def test_format_without_reader_or_writer(self):
        with pytest.raises(TypeError, match='reader'):

            class EmptyFormat(TextFileReader, metaclass=TextReaderMeta):
                file_type = TextFileType.TXT

    def test_reader_without_sniff(self):
        with pytest.raises(TypeError, match='sniff'):

            class NoSniffReader(TextFileReader, metaclass=TextReaderMeta):
                file_type = TextFileType.TXT

                def read(self) -> TextData: ...

    def test_several_writers_the_first_is_the_default(self, tmp_path):
        """A subclass of a format inherits its file type and customises its writer"""

        class ShoutingTxtFile(TxtFileReader):
            @classmethod
            def _write(cls, data: TextData, file: Path, *, metadata=None) -> None:
                file.write_text(data.content.upper(), encoding='utf-8')

        try:
            assert ShoutingTxtFile.file_type is TextFileType.TXT
            assert TextReaderMeta.formats(TextFileType.TXT)[-1] is ShoutingTxtFile
            assert TextReaderMeta.writer(TextFileType.TXT) is TxtFileReader

            # write_file uses the default writer, the other one is used directly
            written = TextReaderMeta.write_file(TextData('hello'), tmp_path / 'a.txt')
            assert written.file.read_text() == 'hello'
            written = ShoutingTxtFile.write(TextData('hello'), tmp_path / 'b.txt')
            assert isinstance(written, ShoutingTxtFile)
            assert written.file.read_text() == 'HELLO'
        finally:
            # Leave the registry as the other tests expect it
            FileFormatMeta.registry[TextFileType][TextFileType.TXT].remove(ShoutingTxtFile)

    def test_class_defined_again_replaces_the_old_one(self):
        def define():
            class CsvAgain(TextFileReader, metaclass=TextReaderMeta):
                file_type = TextFileType.CSV

                @classmethod
                def _write(cls, data: TextData, file: Path, *, metadata=None) -> None: ...

            return CsvAgain

        first = define()
        try:
            assert TextReaderMeta.formats(TextFileType.CSV) == [CsvFileReader, first]

            # In the old one's place, so the default writer stays the same
            second = define()
            assert second is not first
            assert TextReaderMeta.formats(TextFileType.CSV) == [CsvFileReader, second]
            assert TextReaderMeta.writer(TextFileType.CSV) is second
        finally:
            # Leave the registry as the other tests expect it
            FileFormatMeta.registry[TextFileType][TextFileType.CSV].pop()

    def test_write_file(self, tmp_path):
        written = TextReaderMeta.write_file(TextData('hello'), tmp_path / 'out.txt')
        assert isinstance(written, TxtFileReader)
        assert TextReaderMeta.read_file(written.file).content == 'hello'

        # Writer-only formats are written, but not read
        written = TextReaderMeta.write_file(TextData('title'), tmp_path / 'out.md')
        assert isinstance(written, MdFileWriter)
        with pytest.raises(NotImplementedError):
            TextReaderMeta.read_file(written.file)

    def test_write_file_options_passed_on(self, test_dir):
        file = test_dir / 'test.txt'
        with pytest.raises(FileExistsError):
            TextReaderMeta.write_file(TextData('new'), file)
        TextReaderMeta.write_file(TextData('new'), file, metadata='title', overwrite=True)
        assert file.read_text() == 'title\nnew'

    def test_write_file_with_file_type(self, tmp_path):
        # Any extension, a member or a value of the family's enum
        written = TextReaderMeta.write_file(TextData('a'), tmp_path / 'out.text', file_type=TextFileType.TXT)
        assert isinstance(written, TxtFileReader)
        written = TextReaderMeta.write_file(TextData('a'), tmp_path / 'out.markdown', file_type='md')
        assert isinstance(written, MdFileWriter)

        with pytest.raises(ValueError):
            TextReaderMeta.write_file(TextData('a'), tmp_path / 'out.txt', file_type='docx')
        with pytest.raises(NotImplementedError):
            TextReaderMeta.write_file(TextData('a'), tmp_path / 'out.csv', file_type=TextFileType.CSV)

    def test_write_file_with_file_type_of_another_family(self, tmp_path):
        class ForeignFileType(StrEnum):
            TXT = 'txt'

        with pytest.raises(ValueError):
            TextReaderMeta.write_file(TextData('a'), tmp_path / 'out.txt', file_type=ForeignFileType.TXT)
        assert not (tmp_path / 'out.txt').exists()

    def test_write_file_by_extension_without_writer(self, tmp_path):
        with pytest.raises(NotImplementedError):
            TextReaderMeta.write_file(TextData('a,b'), tmp_path / 'out.csv')
        with pytest.raises(ValueError):
            TextReaderMeta.write_file(TextData('a'), tmp_path / 'out.unsupported')

    def test_write_file_with_extension_of_several_file_types(self, tmp_path):
        """Two file types with a writer and one extension: the file type must be given"""

        class CifFileType(StrEnum):
            MMCIF = 'mmcif'
            PDCIF = 'pdcif'

        class CifFile(FileContainer[CifFileType, TextData], abc.ABC):
            pass

        class CifMeta(FileFormatMeta[CifFile, CifFileType, TextData]):
            extensions = {CifFileType.MMCIF: ['.cif'], CifFileType.PDCIF: ['.cif']}
            base_class = CifFile

        class MmCifFile(CifFile, metaclass=CifMeta):
            file_type = CifFileType.MMCIF

            @classmethod
            def _write(cls, data: TextData, file: Path, *, metadata=None) -> None:
                file.write_text('mmcif', encoding='utf-8')

        class PdCifFile(CifFile, metaclass=CifMeta):
            file_type = CifFileType.PDCIF

            @classmethod
            def _write(cls, data: TextData, file: Path, *, metadata=None) -> None:
                file.write_text('pdcif', encoding='utf-8')

        file = tmp_path / 'out.cif'
        with pytest.raises(ValueError, match='file_type'):
            CifMeta.write_file(TextData(''), file)
        assert not file.exists()

        assert isinstance(CifMeta.write_file(TextData(''), file, file_type='pdcif'), PdCifFile)
        assert file.read_text() == 'pdcif'

        # FileFormatMeta writes any family's file types, given as members
        written = FileFormatMeta.write_file(TextData(''), file, file_type=CifFileType.MMCIF, overwrite=True)
        assert isinstance(written, MmCifFile)
        assert file.read_text() == 'mmcif'

    def test_get_file_types(self, test_dir):
        """Test that _get_file_types returns the correct file types"""
        txt_file = test_dir / 'test.txt'
        csv_file = test_dir / 'test.csv'
        json_file = test_dir / 'test.json'

        assert TextReaderMeta._get_file_types(txt_file) == [TextFileType.TXT]
        assert TextReaderMeta._get_file_types(csv_file) == [TextFileType.CSV]
        assert TextReaderMeta._get_file_types(json_file) == [TextFileType.JSON]

        # Test with unsupported extension
        unsupported_file = test_dir / 'test.unsupported'
        with pytest.raises(ValueError):
            TextReaderMeta._get_file_types(unsupported_file)

    def test_read_file(self, test_dir):
        """Test that read_file returns the correct data"""
        txt_file = test_dir / 'test.txt'
        csv_file = test_dir / 'test.csv'
        json_file = test_dir / 'test.json'

        # Test reading valid files
        txt_data = TextReaderMeta.read_file(txt_file)
        assert isinstance(txt_data, TextData)
        assert txt_data.content == 'This is a text file.'

        csv_data = TextReaderMeta.read_file(csv_file)
        assert isinstance(csv_data, TextData)
        assert 'column1,column2,column3' in csv_data.content

        json_data = TextReaderMeta.read_file(json_file)
        assert isinstance(json_data, TextData)
        assert '{"key1": "value1", "key2": "value2"}' == json_data.content

        # Test reading non-existent file
        with pytest.raises(FileNotFoundError):
            TextReaderMeta.read_file('nonexistent_file.txt')

        # Test reading a directory
        with pytest.raises(FileNotFoundError):
            TextReaderMeta.read_file(test_dir)

        # Test reading unsupported file
        unsupported_file = test_dir / 'test.unsupported'
        with pytest.raises(ValueError):
            TextReaderMeta.read_file(unsupported_file)

        # Test reading invalid json file (should fail sniff check)
        invalid_json = test_dir / 'invalid.json'
        with pytest.raises(ValueError):
            TextReaderMeta.read_file(invalid_json)

    def test_multiple_readers_for_same_type(self, test_dir):
        """Test that multiple readers can be registered for the same file type"""

        # Create a new reader for TXT files
        class AlternativeTxtReader(TextFileReader, metaclass=TextReaderMeta):
            file_type = TextFileType.TXT

            @staticmethod
            def sniff(file: str | Path) -> bool:
                # This reader only handles files with 'alternative' in the name
                return str(file).lower().endswith('.txt') and 'alternative' in str(file).lower()

            def read(self) -> TextData:
                with open(self.file, 'r', encoding='utf-8') as f:
                    content = f'Alternative: {f.read()}'
                return TextData(content)

        # Create an alternative txt file
        alt_txt_file = test_dir / 'alternative.txt'
        alt_txt_file.write_text('This is an alternative text file.')

        # Regular txt file
        regular_txt_file = test_dir / 'test.txt'

        # Verify both readers are registered
        assert TextReaderMeta.readers(TextFileType.TXT) == [TxtFileReader, AlternativeTxtReader]

        # Test sniff function
        assert TxtFileReader.sniff(regular_txt_file) is True
        assert AlternativeTxtReader.sniff(regular_txt_file) is False

        assert TxtFileReader.sniff(alt_txt_file) is True
        assert AlternativeTxtReader.sniff(alt_txt_file) is True

        # Test read_file
        # Regular file should be read by TxtFileReader (first in registry that sniffs successfully)
        regular_data = TextReaderMeta.read_file(regular_txt_file)
        assert regular_data.content == 'This is a text file.'

        # Readers are tried in the order of registration, so TxtFileReader reads it too
        assert TextReaderMeta.read_file(alt_txt_file).content == 'This is an alternative text file.'
        alt_reader = AlternativeTxtReader(alt_txt_file)
        alt_data = alt_reader.read()
        assert alt_data.content == 'Alternative: This is an alternative text file.'

    def test_metaclass_errors(self):
        """Test that the metaclass raises appropriate errors"""

        # Test with empty extensions
        with pytest.raises(TypeError, match='extensions'):

            class EmptyExtensionsMeta(FileFormatMeta[TextFileReader, TextFileType, TextData]):
                extensions = {}  # Empty extensions
                base_class = TextFileReader

            class EmptyExtensionsReader(TextFileReader, metaclass=EmptyExtensionsMeta):
                file_type = TextFileType.TXT

                def read(self) -> TextData: ...

                def sniff(self, path: str) -> bool: ...

        # Test missing base_class
        with pytest.raises(TypeError, match='base class'):

            class NoBaseClassMeta(FileFormatMeta[TextFileReader, TextFileType, TextData]):
                extensions = {TextFileType.TXT: ['.txt']}
                # Missing base_class

            class NoBaseClassReader(TextFileReader, metaclass=NoBaseClassMeta):
                file_type = TextFileType.TXT

                def read(self) -> TextData: ...

                def sniff(self, path: str) -> bool: ...

        # Test class not inheriting from base_class
        class DifferentBase:
            pass

        class ValidMeta(FileFormatMeta[TextFileReader, TextFileType, TextData]):
            extensions = {TextFileType.TXT: ['.txt']}
            base_class = TextFileReader

        with pytest.raises(TypeError, match='inherit'):

            class InvalidReader(DifferentBase, metaclass=ValidMeta):
                file_type = TextFileType.TXT


# Tests for concrete readers
class TestConcreteReaders:
    def test_txt_reader_sniff(self, test_dir):
        """Test that TxtFileReader.sniff correctly identifies txt files"""
        txt_file = test_dir / 'test.txt'
        csv_file = test_dir / 'test.csv'

        assert TxtFileReader.sniff(txt_file) is True
        assert TxtFileReader.sniff(csv_file) is False

    def test_csv_reader_sniff(self, test_dir):
        """Test that CsvFileReader.sniff correctly identifies csv files"""
        csv_file = test_dir / 'test.csv'
        txt_file = test_dir / 'test.txt'

        assert CsvFileReader.sniff(csv_file) is True
        assert CsvFileReader.sniff(txt_file) is False

        # Create a .csv file without commas
        no_commas_csv = test_dir / 'no_commas.csv'
        no_commas_csv.write_text('This is not a CSV file')
        assert CsvFileReader.sniff(no_commas_csv) is False

    def test_json_reader_sniff(self, test_dir):
        """Test that JsonFileReader.sniff correctly identifies json files"""
        json_file = test_dir / 'test.json'
        txt_file = test_dir / 'test.txt'

        assert JsonFileReader.sniff(json_file) is True
        assert JsonFileReader.sniff(txt_file) is False

        # Invalid json file
        invalid_json = test_dir / 'invalid.json'
        assert JsonFileReader.sniff(invalid_json) is False
