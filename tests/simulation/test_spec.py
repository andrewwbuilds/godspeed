"""Sanity checks on the engine interface constants."""

from simulation import spec, types


def test_sentinels_are_disjoint_from_valid_ranges():
    assert spec.NO_SYMBOL not in range(spec.NUM_SYMBOLS)
    assert spec.INVALID_ID < 0
    assert spec.PARAM_HELD_OBJECT >= spec.NUM_ITEM_KINDS
    assert spec.PARAM_DISASSEMBLE >= spec.NUM_GEOMETRIES
    assert spec.NUM_MATERIALS - 1 < spec.NUM_PARAMETERS


def test_enums_are_dense():
    for enum in (spec.ActionType, spec.Direction, spec.ItemKind, spec.SpatialChannel,
                 spec.BioFeature, spec.AgentFeature, spec.ObjectFeature, spec.TerrainType):
        assert [int(e) for e in enum] == list(range(len(enum)))


def test_contract_fields():
    assert types.Observation._fields == (
        "spatial_grid", "biological_state", "inventory", "nearby_agents",
        "nearby_objects", "received_signals", "action_mask")
    assert types.AgentAction._fields == (
        "action_type", "target_id", "direction", "parameter", "emitted_symbol")
    assert types.BirthEvent._fields[1:] == (
        "parent_id", "offspring_id", "parent_genome_id", "offspring_slot")
    assert spec.VIEW_SIZE == 11
