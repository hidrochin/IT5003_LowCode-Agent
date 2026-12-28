import pytest

from scripts import dify


class FakeDb:
    def __init__(self):
        self.sql = []

    def __call__(self, sql):
        self.sql.append(sql)
        if sql.startswith("select"):
            return "app-id|tenant-id"
        return "key-id\nINSERT 0 1" if sql.startswith("insert") else ""


def test_temporary_key_is_deleted_even_after_an_error(monkeypatch):
    db = FakeDb()
    monkeypatch.setattr(dify, "psql", db)
    monkeypatch.delenv("SOME_KEY", raising=False)
    with pytest.raises(RuntimeError), dify.service_key("SOME_KEY", "My App") as key:
        assert key.startswith("app-") and key in db.sql[1]
        assert len(db.sql) == 2
        raise RuntimeError
    assert db.sql[2] == "delete from api_tokens where id = 'key-id';"


def test_a_key_from_the_environment_needs_no_database(monkeypatch):
    monkeypatch.setattr(dify, "psql", lambda sql: pytest.fail("database used"))
    monkeypatch.setenv("SOME_KEY", "app-mine")
    with dify.service_key("SOME_KEY", "My App") as key:
        assert key == "app-mine"


def test_unknown_app_stops_with_a_message(monkeypatch):
    monkeypatch.setattr(dify, "psql", lambda sql: "")
    monkeypatch.delenv("SOME_KEY", raising=False)
    with pytest.raises(SystemExit, match="No Dify app"), dify.service_key("SOME_KEY", "Nope"):
        pass


def test_events_skips_lines_that_are_not_events():
    class Response:
        def iter_lines(self):
            return iter(["event: ping", "", 'data: {"event": "a"}', "data:", "data: not json",
                         'data: {"event": "b"}'])  # fmt: skip

    assert [e["event"] for e in dify.events(Response())] == ["a", "b"]
