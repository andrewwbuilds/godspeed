"""SYNTHETIC analytics fixtures with planted ground truth and matched nulls (Engineer 3, GODS-8).

Every dataset produced here is labeled ``SYNTHETIC`` in each row and in file metadata. These are
test fixtures for the emergence analytics engine, not simulation results.
"""

from mocks.analytics_fixtures.base import (
    DATA_LABEL,
    FixtureBundle,
    concat_events,
    make_births,
    make_events,
)

__all__ = ["DATA_LABEL", "FixtureBundle", "concat_events", "make_births", "make_events"]
