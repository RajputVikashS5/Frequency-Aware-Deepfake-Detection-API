import asyncio
from datetime import datetime
from types import SimpleNamespace
from uuid import UUID

import pytest


class _PageResult:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return self

    def all(self):
        return self._rows


class _PaginationSession:
    def __init__(self, rows):
        self.rows = rows
        self.cursor = None

    async def execute(self, statement):
        if self.cursor is None:
            eligible = self.rows
        else:
            sql = str(statement)
            assert "analyses.created_at <" in sql
            assert "analyses.id <" in sql
            cursor_created_at, cursor_id = self.cursor
            eligible = [
                row
                for row in self.rows
                if (row.created_at, row.id) < (cursor_created_at, cursor_id)
            ]

        eligible = sorted(
            eligible, key=lambda row: (row.created_at, row.id), reverse=True
        )
        return _PageResult(eligible[: statement._limit_clause.value])


def test_same_timestamp_rows_continue_across_two_item_pages():
    pytest.importorskip("sqlalchemy")
    from backend.app.history_service import (
        decode_analysis_cursor,
        list_all_analyses,
    )

    timestamp = datetime(2025, 1, 1, 12, 0, 0)
    rows = [
        SimpleNamespace(created_at=timestamp, id=str(UUID(int=value)))
        for value in range(1, 6)
    ]
    session = _PaginationSession(rows)

    async def collect_pages():
        collected = []
        cursor = None
        while True:
            session.cursor = (
                decode_analysis_cursor(cursor) if cursor is not None else None
            )
            page, cursor = await list_all_analyses(
                session, limit=2, cursor=cursor
            )
            collected.extend(row.id for row in page)
            if cursor is None:
                return collected

    actual = asyncio.run(collect_pages())
    expected = sorted((row.id for row in rows), reverse=True)
    assert actual == expected


def test_cursor_rejects_malformed_tokens():
    from backend.app.history_service import decode_analysis_cursor

    with pytest.raises(ValueError):
        decode_analysis_cursor("not-a-cursor")
