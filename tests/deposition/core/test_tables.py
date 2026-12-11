from typing import Any

import pytest

from xtl.deposition.core.tables import SourceOptions, TargetMetadata
from xtl_core.options import Option, OptionsValidationError


class Options(SourceOptions):
    sigma: str = Option(default='sqrt')


class Metadata(TargetMetadata):
    _current_version = '2.0.0'

    title: str | None = Option(default=None)


# Format 2.0.0 renamed `name` to `title`
@Metadata.upgrade_step(to='2.0.0')
def _rename(data: dict[str, Any]) -> dict[str, Any]:
    data['title'] = data.pop('name', None)
    return data


class TestVersionedTable:
    def test_default_format(self):
        assert Options().format == '1.0.0'

    def test_subclass_format(self):
        assert Metadata().format == '2.0.0'

    def test_missing_format_is_current(self):
        assert Metadata.from_dict({'title': 'T'}).format == '2.0.0'

    def test_upgrade(self):
        metadata = Metadata.from_dict({'format': '1.0.0', 'name': 'T'})
        assert (metadata.format, metadata.title) == ('2.0.0', 'T')

    def test_current_not_upgraded(self):
        assert Metadata.from_dict({'format': '2.0.0', 'title': 'T'}).title == 'T'

    def test_unknown_key(self):
        with pytest.raises(OptionsValidationError):
            Options.from_dict({'sigam': 'profile'})

    def test_to_dict(self):
        assert Options().to_dict() == {'format': '1.0.0', 'sigma': 'sqrt'}

    def test_toml_round_trip(self):
        metadata = Metadata(title='T')
        assert Metadata.from_toml(metadata.to_toml()) == metadata

    def test_lower_version_rejected(self):
        with pytest.raises(TypeError, match='cannot lower'):

            class Older(Metadata):
                _current_version = '1.0.0'
