"""Review comments (read, reply, resolve, reopen) via the Overleaf web API.

Comments are not part of the Git bridge, so these tools use the session cookie
(``OVERLEAF_SESSION``) like compile and create_project, plus the same CSRF
token fetch (``compile._csrf_token``) for the mutating calls.

The read side (``/threads`` + ``/ranges`` joined, offsets mapped to file and
line by matching the highlighted text against the git checkout) is a port of
PR #11 of mjyoo2/OverleafMCP by jQrgen (MIT):
https://github.com/mjyoo2/OverleafMCP/pull/11

Routes, as called by Overleaf's own editor
(services/web/frontend/js/features/review-panel/context/threads-context.tsx):

    GET  /project/:id/threads
    GET  /project/:id/ranges
    POST /project/:id/thread/:thread_id/messages           {"content": ...}
    POST /project/:id/doc/:doc_id/thread/:thread_id/resolve
    POST /project/:id/doc/:doc_id/thread/:thread_id/reopen

These are internal endpoints, not a published API, and may change.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
import logging
from typing import Any

import httpx

from .compile import _csrf_token, _headers
from .config import OVERLEAF_BASE_URL, ProjectConfig
from . import git_client

logger = logging.getLogger("overleaf-mcp")

_EXPIRED = (
    "Overleaf rejected the session cookie for {path} (HTTP {status}). It has "
    "probably expired: copy a fresh `overleaf_session2` cookie from a "
    "logged-in browser."
)


def _check(r: httpx.Response, path: str) -> None:
    """Raise a clear error for rejected sessions (403 / login redirect / HTML)."""
    loc = r.headers.get("location", "")
    ctype = r.headers.get("content-type", "")
    if (
        r.status_code in (401, 403)
        or (300 <= r.status_code < 400 and "login" in loc)
        or (r.is_success and r.content and "json" not in ctype)
    ):
        raise RuntimeError(_EXPIRED.format(path=path, status=r.status_code))
    if not r.is_success:
        raise RuntimeError(f"Overleaf returned HTTP {r.status_code} for {path}")


def _get_json(path: str) -> Any:
    r = httpx.get(
        f"{OVERLEAF_BASE_URL}{path}",
        headers={**_headers(), "Accept": "application/json"},
        follow_redirects=False,
        timeout=30,
    )
    _check(r, path)
    return r.json()


def _post(project_id: str, path: str, body: dict | None = None) -> None:
    csrf = _csrf_token(project_id)
    r = httpx.post(
        f"{OVERLEAF_BASE_URL}{path}",
        json=body,
        headers={
            **_headers(),
            "Accept": "application/json",
            "x-csrf-token": csrf,
        },
        follow_redirects=False,
        timeout=30,
    )
    # Resolve/reopen answer 204 with an empty body; _check tolerates that.
    _check(r, path)


def _author(m: dict) -> str:
    u = m.get("user") or {}
    full = " ".join(x for x in (u.get("first_name"), u.get("last_name")) if x)
    return u.get("name") or full or u.get("email") or m.get("user_id") or "unknown"


def _iso(ts: Any) -> str | None:
    if ts is None:
        return None
    try:
        return datetime.fromtimestamp(float(ts) / 1000, tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return str(ts)


def _line_of(content: str, offset: int) -> int:
    return content.count("\n", 0, max(offset, 0)) + 1


def _locate(files: dict[str, str], op: dict) -> tuple[str, int, bool] | None:
    """Exact offset match wins; else a unique occurrence of the text; else None."""
    text, pos = op.get("c") or "", op.get("p") or 0
    if not text:
        return None
    for path, content in files.items():
        if content[pos:pos + len(text)] == text:
            return path, _line_of(content, pos), True
    hits: list[tuple[str, int, bool]] = []
    for path, content in files.items():
        i = content.find(text)
        while i != -1 and len(hits) < 2:
            hits.append((path, _line_of(content, i), False))
            i = content.find(text, i + 1)
        if len(hits) > 1:
            break
    return hits[0] if len(hits) == 1 else None


def _messages(thread: dict) -> list[dict]:
    return [
        {"author": _author(m), "timestamp": _iso(m.get("timestamp")), "content": m.get("content", "")}
        for m in thread.get("messages") or []
    ]


def build_comments(threads: dict, ranges: list, files: dict[str, str],
                   include_resolved: bool = False) -> list[dict]:
    """Join threads and ranges into a flat list. Pure: no I/O."""
    out: list[dict] = []
    anchored: set[str] = set()
    for doc in ranges or []:
        for c in ((doc or {}).get("ranges") or {}).get("comments") or []:
            op = c.get("op") or {}
            tid = op.get("t") or c.get("id")
            anchored.add(tid)
            thread = (threads or {}).get(tid)
            if not thread or (thread.get("resolved") and not include_resolved):
                continue
            loc = _locate(files, op)
            out.append({
                "thread_id": tid,
                "doc_id": doc.get("id"),
                "file": loc[0] if loc else None,
                "line": loc[1] if loc else None,
                "location_exact": bool(loc and loc[2]),
                "offset": op.get("p"),
                "highlighted_text": op.get("c", ""),
                "resolved": bool(thread.get("resolved")),
                "messages": _messages(thread),
            })
    # Threads whose anchor text was deleted have no range but still exist.
    for tid, thread in (threads or {}).items():
        if tid in anchored or (thread.get("resolved") and not include_resolved):
            continue
        out.append({
            "thread_id": tid, "doc_id": None, "file": None, "line": None,
            "location_exact": False, "offset": None, "highlighted_text": None,
            "resolved": bool(thread.get("resolved")), "messages": _messages(thread),
        })
    out.sort(key=lambda x: (x["file"] is None, x["file"] or "", x["offset"] if x["offset"] is not None else 1 << 60))
    return out


def get_comments(project: ProjectConfig, include_resolved: bool = False) -> str:
    pid = project.project_id
    # Fetch first: fails fast on an expired cookie, before any clone/pull.
    threads = _get_json(f"/project/{pid}/threads")
    ranges = _get_json(f"/project/{pid}/ranges")
    # File/line mapping needs the git checkout (OVERLEAF_GIT_TOKEN); without it
    # the comments are still returned, with file and line null.
    files: dict[str, str] = {}
    try:
        for rel in git_client.list_files(project):
            try:
                files[rel] = git_client.read_file(project, rel)
            except (UnicodeDecodeError, OSError):
                continue  # binary file
    except Exception as e:  # noqa: BLE001
        logger.warning("get_comments: git checkout unavailable (%s); file/line left null", type(e).__name__)
    return json.dumps(build_comments(threads, ranges, files, include_resolved), indent=2, ensure_ascii=False)


def reply_to_comment(project_id: str, thread_id: str, content: str) -> str:
    _post(project_id, f"/project/{project_id}/thread/{thread_id}/messages", {"content": content})
    return f"Replied to thread {thread_id}."


def _doc_id_for(project_id: str, thread_id: str) -> str:
    for doc in _get_json(f"/project/{project_id}/ranges") or []:
        for c in ((doc or {}).get("ranges") or {}).get("comments") or []:
            if (c.get("op") or {}).get("t", c.get("id")) == thread_id:
                return doc["id"]
    raise RuntimeError(
        f"Thread {thread_id} has no anchored document (its highlighted text "
        "may have been deleted); pass doc_id explicitly."
    )


def set_resolved(project_id: str, thread_id: str, resolved: bool, doc_id: str | None = None) -> str:
    doc_id = doc_id or _doc_id_for(project_id, thread_id)
    action = "resolve" if resolved else "reopen"
    _post(project_id, f"/project/{project_id}/doc/{doc_id}/thread/{thread_id}/{action}")
    return f"Thread {thread_id} {'resolved' if resolved else 'reopened'}."
