"""Identical inputs must give identical projections: DuckDB's parallel sums are pinned."""

from __future__ import annotations

import duckdb

from fplass.ingest.warehouse import single_threaded, single_threaded_queries


def _threads(con) -> int:
    return int(con.execute("SELECT current_setting('threads')").fetchone()[0])


def test_single_threaded_runs_on_one_thread_and_restores_the_setting():
    con = duckdb.connect()
    con.execute("SET threads TO 4")
    with single_threaded(con):
        assert _threads(con) == 1
    assert _threads(con) == 4


def test_the_decorator_restores_the_setting_after_an_error():
    con = duckdb.connect()
    con.execute("SET threads TO 3")

    @single_threaded_queries
    def failing(connection):
        assert _threads(connection) == 1
        raise RuntimeError("boom")

    try:
        failing(con)
    except RuntimeError:
        pass
    assert _threads(con) == 3
