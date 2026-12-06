"""Event vocabulary the analytics reads.

``SimulationEvent.event_type`` and payload keys are owned by Engineer 1 (contracts/README.md).
Until their vocabulary is final, analytics reads the names below; every name is configurable by
passing a different :class:`Vocabulary`, so mapping a real simulation is a config change, not a
code change. Every event's ``location`` column is used as the agent's position at that tick.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Vocabulary:
    # movement / telemetry (location column carries the position)
    move: str = "move"
    position: str = "position"
    # communication
    emit: str = "emit"  # agent_id = sender; payload[symbol_key]
    receive: str = "receive"  # agent_id = receiver, target_id = sender; payload[symbol_key]
    symbol_key: str = "symbol"
    # behaviour (receiver response, behavioural profiles, culture variants)
    action: str = "action"  # payload[action_key]
    action_key: str = "action"
    # analyst-side context features derived from authoritative world state (not agent memory)
    context: str = "context"  # agent_id; payload {context_name_key, context_value_key}
    context_name_key: str = "name"
    context_value_key: str = "value"
    # economy
    give: str = "give"  # agent_id = giver, target_id = recipient; payload {item, amount}
    pickup: str = "pickup"
    drop: str = "drop"
    consume: str = "consume"
    produce: str = "harvest"
    item_key: str = "item"
    amount_key: str = "amount"
    # objects / assemblies
    attach: str = "attach"  # payload {assembly_id, part_a, part_b, type_a, type_b}
    detach: str = "detach"
    use: str = "use"  # payload {assembly_id, yield}
    assembly_key: str = "assembly_id"
    part_a_key: str = "part_a"
    part_b_key: str = "part_b"
    type_a_key: str = "type_a"
    type_b_key: str = "type_b"
    yield_key: str = "yield"
    # life cycle
    death: str = "death"
    policy_assign: str = "policy_assign"  # payload {policy_id}
    policy_key: str = "policy_id"
    # generic interactions counted as social edges
    attack: str = "attack"
    manipulate: str = "manipulate"


DEFAULT_VOCAB = Vocabulary()
