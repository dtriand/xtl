"""
A small DDL2 dictionary for the tests, laid out as PDBx/mmCIF is, with one of each thing gemmi checks.

Categories ``sample`` (key ``id``) and ``measurement`` (key ``id``, ``sample_id`` a child of ``sample.id``):

* ``sample.kind``: an enumeration, ``crystal`` or ``powder``
* ``sample.temp``: a float, ``_item_range`` 0 to 1000
* ``sample.instrument``: free text in the dictionary, but a deposition list (``_pdbx_item_enumeration``) of ``ID22`` or
  ``I04``, and ``sample.size`` a deposition range (``_pdbx_item_range``) of 0.01 to 10
* ``measurement`` is marked for a context (``_pdbx_category_context``)

Category ``atom`` (key ``id``): ``sample_id`` and ``seq`` are a linked group (``_pdbx_item_linked_group_list``), as
``_atom_site`` and ``_entity_poly_seq`` in PDBx/mmCIF, with parents ``sample.id`` and ``sample.seq``.
"""

DICTIONARY = """\
data_test.dic
_datablock.id                 test.dic
_dictionary.title             test.dic
_dictionary.datablock_id      test.dic
_dictionary.version           1.2

loop_
_item_type_list.code
_item_type_list.primitive_code
_item_type_list.construct
code   char  '[_,.;:"&<>()/\\{}'`~!@#$%A-Za-z0-9*|+-]*'
text   char  '[][ \\n\\t()_,.;:"&<>/\\{}'`~!@#$%?+=*A-Za-z0-9|^-]*'
float  numb  '-?(([0-9]+)[.]?|([0-9]*[.][0-9]+))([(][0-9]+[)])?([eE][+-]?[0-9]+)?'

loop_
_pdbx_item_linked_group_list.child_category_id
_pdbx_item_linked_group_list.link_group_id
_pdbx_item_linked_group_list.child_name
_pdbx_item_linked_group_list.parent_name
_pdbx_item_linked_group_list.parent_category_id
atom  1  '_atom.sample_id'  '_sample.id'   sample
atom  1  '_atom.seq'        '_sample.seq'  sample

save_sample
    _category.id                  sample
    _category.mandatory_code      no
    _category_key.name            '_sample.id'
    save_

save__sample.id
    _item.name                    '_sample.id'
    _item.category_id             sample
    _item.mandatory_code          yes
    _item_type.code               code
    loop_
    _item_linked.child_name
    _item_linked.parent_name
    '_measurement.sample_id'      '_sample.id'
    save_

save__sample.kind
    _item.name                    '_sample.kind'
    _item.category_id             sample
    _item.mandatory_code          yes
    _item_type.code               code
    loop_
    _item_enumeration.value
    crystal
    powder
    save_

save__sample.temp
    _item.name                    '_sample.temp'
    _item.category_id             sample
    _item.mandatory_code          no
    _item_type.code               float
    loop_
    _item_range.minimum
    _item_range.maximum
    0.0    0.0
    0.0    1000.0
    save_

save__sample.instrument
    _item.name                    '_sample.instrument'
    _item.category_id             sample
    _item.mandatory_code          no
    _item_type.code               text
    loop_
    _pdbx_item_enumeration.name
    _pdbx_item_enumeration.value
    _pdbx_item_enumeration.detail
    '_sample.instrument'  ID22  .
    '_sample.instrument'  I04   .
    save_

save__sample.size
    _item.name                    '_sample.size'
    _item.category_id             sample
    _item.mandatory_code          no
    _item_type.code               float
    loop_
    _pdbx_item_range.name
    _pdbx_item_range.minimum
    _pdbx_item_range.maximum
    '_sample.size'  0.01  0.01
    '_sample.size'  0.01  10.0
    save_

save_measurement
    _category.id                  measurement
    _category.mandatory_code      no
    _category_key.name            '_measurement.id'
    _pdbx_category_context.type          EMDB_PUBLIC
    _pdbx_category_context.category_id   measurement
    save_

save__measurement.id
    _item.name                    '_measurement.id'
    _item.category_id             measurement
    _item.mandatory_code          yes
    _item_type.code               code
    save_

save__measurement.sample_id
    _item.name                    '_measurement.sample_id'
    _item.category_id             measurement
    _item.mandatory_code          yes
    _item_type.code               code
    save_

save__sample.seq
    _item.name                    '_sample.seq'
    _item.category_id             sample
    _item.mandatory_code          no
    _item_type.code               code
    save_

save_atom
    _category.id                  atom
    _category.mandatory_code      no
    _category_key.name            '_atom.id'
    save_

save__atom.id
    _item.name                    '_atom.id'
    _item.category_id             atom
    _item.mandatory_code          yes
    _item_type.code               code
    save_

save__atom.sample_id
    _item.name                    '_atom.sample_id'
    _item.category_id             atom
    _item.mandatory_code          no
    _item_type.code               code
    save_

save__atom.seq
    _item.name                    '_atom.seq'
    _item.category_id             atom
    _item.mandatory_code          no
    _item_type.code               code
    save_
"""

VALID = """\
data_test
_sample.id          1
_sample.kind        powder
_sample.temp        295
_sample.instrument  ID22
_sample.size        0.5
_sample.seq         5
#
loop_
_measurement.id
_measurement.sample_id
1  1
2  1
#
loop_
_atom.id
_atom.sample_id
_atom.seq
a1 1 5
a2 1 .
"""
