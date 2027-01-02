from __future__ import annotations

from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from deeptutor.api.routers import book as routes
from deeptutor.book import kb_health as health
from deeptutor.book.blocks import text
from deeptutor.book.blocks._rag_helpers import RagLookup
from deeptutor.book.models import Book, BookStatus, Chapter, PageStatus, Spine
from deeptutor.knowledge.manager import KnowledgeBaseManager
from deeptutor.multi_user import paths
from tests.book.test_kb_health_drift import _page, _storage


@pytest.mark.parametrize(
    "action, expected",
    [
        ("compile", 200),
        ("compile_then_check", 200),
        ("no_recompile", 409),
        ("rename_only", 409),
    ],
)
def test_confirm(tmp_path, monkeypatch, action, expected):
    monkeypatch.setattr("deeptutor.book.storage._storages", {})
    monkeypatch.setattr("deeptutor.book.engine._engines", {})
    store = _storage(tmp_path, monkeypatch)
    kb = KnowledgeBaseManager(base_dir=str(tmp_path / "kbs"))
    source = kb.base_dir / "kb" / "raw" / "guide.md"
    source.parent.mkdir(parents=True)
    kb.register_knowledge_base("kb")
    monkeypatch.setattr(paths, "SYSTEM_ROOT", tmp_path / "system")
    monkeypatch.setattr(health, "_current_manager", lambda: kb)

    source.write_text("v1", encoding="utf-8")
    page = _page("pg_one", source.name)
    page.updated_at = page.created_at
    page.blocks[0].payload = {"body": "v1"}
    page.blocks[0].source_anchors[0].snippet = "v1"
    bid = page.book_id
    url = f"/api/books/{bid}"
    chapter = Chapter(id=page.chapter_id, title=page.title, page_ids=[page.id])
    store.save_book(
        Book(
            id=bid,
            title="Book",
            knowledge_bases=["kb"],
            status=BookStatus.READY,
            chapter_count=1,
            page_count=1,
        )
    )
    store.save_spine(Spine(book_id=bid, chapters=[chapter]))
    store.save_page(page)
    owner = routes.resolve_book(bid)
    assert owner.source == "own" and owner.engine.storage is store
    health.refresh_book_fingerprints(bid, storage=store, manager=kb)
    source.write_text("v2", encoding="utf-8")

    ref = page.blocks[0].source_anchors[0].model_copy(update={"snippet": "v2"})
    lookup = RagLookup(text="v2", anchors=[ref], used=True)
    monkeypatch.setattr(text, "optional_rag_lookup", AsyncMock(return_value=lookup))
    writer = AsyncMock(return_value="v2")
    monkeypatch.setattr(text, "llm_text", writer)
    app = FastAPI()
    app.include_router(routes.router, prefix="/api")

    def check(client):
        response = client.get(url + "/health")
        assert response.status_code == 200, response.text
        return response.json()["kb_drift"]

    with TestClient(app) as client:
        first = check(client)
        assert first["stale_page_ids"] == [page.id]
        rev = store.load_book(bid).revision
        if action.startswith("compile"):
            r = client.post(
                "/api/books/compile-page",
                json={
                    "book_id": bid,
                    "page_id": page.id,
                    "force": True,
                    "expected_revision": rev,
                },
            )
            assert r.status_code == 200, r.text
            writer.assert_awaited_once()
        if action == "compile_then_check":
            again = check(client)
            assert again["current_fingerprints"] == first["current_fingerprints"]
        if action == "rename_only":
            r = client.patch(
                url + "/chapters/" + chapter.id,
                json={"title": "Renamed", "expected_revision": rev},
            )
            assert r.status_code == 200, r.text
            assert store.load_page(bid, page.id).title == "Renamed"
            writer.assert_not_awaited()
        saved = store.load_page(bid, page.id)
        assert saved.status == PageStatus.READY
        body = saved.blocks[0].payload["body"]
        assert body == ("v2" if action.startswith("compile") else "v1")
        assert saved.blocks[0].source_anchors[0].snippet == body
        before = store.load_book(bid)
        if action != "no_recompile":
            assert before.revision == r.json()["book_revision"]
        r = client.post(
            url + "/refresh-fingerprints",
            params={"force": "false", "expected_revision": before.revision},
        )
        after = store.load_book(bid)
        if r.status_code == 409:
            assert "recompiled" in r.json()["detail"] and page.id in r.json()["detail"]
            assert after.revision == before.revision
        if r.status_code == 200:
            assert after.kb_fingerprints == first["current_fingerprints"]
            assert after.stale_page_ids == []
            assert not check(client)["has_drift"]
            assert store.load_page(bid, page.id).blocks[0].payload["body"] == body
        assert r.status_code == expected, r.text


def test_failed_compile_then_extend_page_does_not_clear_drift(tmp_path, monkeypatch):
    """A failed compile record is invalidated; only a successful retry clears drift."""
    monkeypatch.setattr("deeptutor.book.storage._storages", {})
    monkeypatch.setattr("deeptutor.book.engine._engines", {})
    store = _storage(tmp_path, monkeypatch)
    kb = KnowledgeBaseManager(base_dir=str(tmp_path / "kbs"))
    source = kb.base_dir / "kb" / "raw" / "guide.md"
    source.parent.mkdir(parents=True)
    kb.register_knowledge_base("kb")
    monkeypatch.setattr(paths, "SYSTEM_ROOT", tmp_path / "system")
    monkeypatch.setattr(health, "_current_manager", lambda: kb)

    source.write_text("v1", encoding="utf-8")
    page = _page("pg_one", source.name)
    page.updated_at = page.created_at
    page.blocks[0].payload = {"body": "v1"}
    page.blocks[0].source_anchors[0].snippet = "v1"
    bid = page.book_id
    url = f"/api/books/{bid}"
    chapter = Chapter(id=page.chapter_id, title=page.title, page_ids=[page.id])
    store.save_book(
        Book(
            id=bid,
            title="Book",
            knowledge_bases=["kb"],
            status=BookStatus.READY,
            chapter_count=1,
            page_count=1,
        )
    )
    store.save_spine(Spine(book_id=bid, chapters=[chapter]))
    store.save_page(page)
    health.refresh_book_fingerprints(bid, storage=store, manager=kb)
    source.write_text("v2", encoding="utf-8")

    ref = page.blocks[0].source_anchors[0].model_copy(update={"snippet": "v2"})
    lookup = RagLookup(text="v2", anchors=[ref], used=True)
    monkeypatch.setattr(text, "optional_rag_lookup", AsyncMock(return_value=lookup))
    writer = AsyncMock(return_value="v2")
    monkeypatch.setattr(text, "llm_text", writer)
    app = FastAPI()
    app.include_router(routes.router, prefix="/api")

    with TestClient(app) as client:
        first = client.get(url + "/health").json()["kb_drift"]
        assert first["stale_page_ids"] == [page.id]
        rev = store.load_book(bid).revision

        writer.side_effect = RuntimeError("writer down")
        failed = client.post(
            "/api/books/compile-page",
            json={"book_id": bid, "page_id": page.id, "force": True, "expected_revision": rev},
        )
        assert failed.status_code in (200, 500), failed.text
        broken = store.load_page(bid, page.id)
        assert broken.status in (PageStatus.PARTIAL, PageStatus.ERROR)
        assert broken.compiled_at == 0.0
        assert broken.compiled_fingerprints == health.fingerprint_kbs(["kb"], manager=kb)

        again = client.get(url + "/health").json()["kb_drift"]
        assert again["stale_page_ids"] == [page.id]

        preview = client.post(
            f"/api/books/{bid}/edits/preview",
            json={
                "action": "extend_page",
                "page_id": page.id,
                "title": "Extra",
                "body": "More text",
            },
        )
        assert preview.status_code == 200, preview.text
        applied = client.post(
            f"/api/books/{bid}/edits/{preview.json()['id']}/apply",
            json={"expected_revision": store.load_book(bid).revision},
        )
        assert applied.status_code == 200, applied.text
        extended = store.load_page(bid, page.id)
        assert extended.status.value == "ready"
        assert extended.compiled_at == 0.0

        refused = client.post(
            url + "/refresh-fingerprints",
            params={"force": "false", "expected_revision": store.load_book(bid).revision},
        )
        assert refused.status_code == 409, refused.text
        assert "recompiled" in refused.json()["detail"]

        writer.side_effect = None
        retried = client.post(
            "/api/books/compile-page",
            json={
                "book_id": bid,
                "page_id": page.id,
                "force": True,
                "expected_revision": store.load_book(bid).revision,
            },
        )
        assert retried.status_code == 200, retried.text
        repaired = store.load_page(bid, page.id)
        assert repaired.status == PageStatus.READY
        assert repaired.compiled_at > 0
        assert repaired.compiled_fingerprints == health.fingerprint_kbs(["kb"], manager=kb)

        confirmed = client.post(
            url + "/refresh-fingerprints",
            params={"force": "false", "expected_revision": store.load_book(bid).revision},
        )
        assert confirmed.status_code == 200, confirmed.text
        assert confirmed.json()["stale_page_ids"] == []


def test_resume_after_source_change_regenerates_reused_blocks(tmp_path, monkeypatch):
    """Resuming a partial page on newer sources must not keep older ready blocks."""
    monkeypatch.setattr("deeptutor.book.storage._storages", {})
    monkeypatch.setattr("deeptutor.book.engine._engines", {})
    store = _storage(tmp_path, monkeypatch)
    kb = KnowledgeBaseManager(base_dir=str(tmp_path / "kbs"))
    source = kb.base_dir / "kb" / "raw" / "guide.md"
    source.parent.mkdir(parents=True)
    kb.register_knowledge_base("kb")
    monkeypatch.setattr(paths, "SYSTEM_ROOT", tmp_path / "system")
    monkeypatch.setattr(health, "_current_manager", lambda: kb)

    source.write_text("v1", encoding="utf-8")
    page = _page("pg_two", source.name)
    second = page.blocks[0].model_copy(deep=True)
    second.id = "blk_pg_two_2"
    page.blocks.append(second)
    page.updated_at = page.created_at
    for block in page.blocks:
        block.payload = {"body": "v1"}
        block.source_anchors[0].snippet = "v1"
    bid = page.book_id
    url = f"/api/books/{bid}"
    chapter = Chapter(id=page.chapter_id, title=page.title, page_ids=[page.id])
    store.save_book(
        Book(
            id=bid,
            title="Book",
            knowledge_bases=["kb"],
            status=BookStatus.READY,
            chapter_count=1,
            page_count=1,
        )
    )
    store.save_spine(Spine(book_id=bid, chapters=[chapter]))
    store.save_page(page)
    health.refresh_book_fingerprints(bid, storage=store, manager=kb)
    source.write_text("v2", encoding="utf-8")

    ref = page.blocks[0].source_anchors[0].model_copy(update={"snippet": "v2"})
    lookup = RagLookup(text="v2", anchors=[ref], used=True)
    monkeypatch.setattr(text, "optional_rag_lookup", AsyncMock(return_value=lookup))
    phase = {"body": "v2", "fail_second": True}
    calls: list[dict] = []

    async def writer(**kwargs):
        calls.append(kwargs)
        if phase["fail_second"] and len(calls) == 2:
            raise RuntimeError("second block failed")
        return phase["body"]

    monkeypatch.setattr(text, "llm_text", writer)
    owner = routes.resolve_book(bid)
    owner.engine.compiler.options.block_retry_attempts = 0
    app = FastAPI()
    app.include_router(routes.router, prefix="/api")

    with TestClient(app) as client:
        first = client.get(url + "/health").json()["kb_drift"]
        assert first["stale_page_ids"] == [page.id]
        rev = store.load_book(bid).revision
        started = client.post(
            "/api/books/compile-page",
            json={"book_id": bid, "page_id": page.id, "force": True, "expected_revision": rev},
        )
        assert started.status_code == 200, started.text
        partial = store.load_page(bid, page.id)
        assert partial.status == PageStatus.PARTIAL
        assert partial.blocks[0].payload["body"] == "v2"
        assert partial.blocks[1].status.value == "error"
        assert partial.compiled_at == 0.0
        assert partial.compiled_fingerprints == health.fingerprint_kbs(["kb"], manager=kb)

        source.write_text("v3", encoding="utf-8")
        phase["body"] = "v3"
        phase["fail_second"] = False
        again = client.get(url + "/health").json()["kb_drift"]
        assert again["stale_page_ids"] == [page.id]
        calls_before = len(calls)
        resumed = client.post(
            "/api/books/compile-page",
            json={
                "book_id": bid,
                "page_id": page.id,
                "force": False,
                "expected_revision": store.load_book(bid).revision,
            },
        )
        assert resumed.status_code == 200, resumed.text
        saved = store.load_page(bid, page.id)
        assert saved.status == PageStatus.READY
        assert [block.payload["body"] for block in saved.blocks] == ["v3", "v3"]
        assert len(calls) == calls_before + 2
        assert saved.compiled_at > 0
        assert saved.compiled_fingerprints == health.fingerprint_kbs(["kb"], manager=kb)

        confirmed = client.post(
            url + "/refresh-fingerprints",
            params={"force": "false", "expected_revision": store.load_book(bid).revision},
        )
        assert confirmed.status_code == 200, confirmed.text
        assert confirmed.json()["stale_page_ids"] == []
