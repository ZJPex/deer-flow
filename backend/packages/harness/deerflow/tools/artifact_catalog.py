"""Read-only discovery of retained artifact handles in the current agent state."""

from __future__ import annotations

import hashlib
import json
import re
from html import escape
from typing import Annotated

from langchain.tools import tool
from pydantic import Field

from deerflow.agents.middlewares.pii_redaction_middleware import redact_text
from deerflow.config.pii_redaction_config import PiiRedactionConfig
from deerflow.tools.types import Runtime

CATALOG_TOOL_NAME = "list_tool_artifacts"
_PAGE_MAX_CHARS = 4000


def build_list_tool_artifacts_tool(pii_config: PiiRedactionConfig | None = None):
    """Bind the assembly's PII policy without reading global config at call time."""

    @tool(CATALOG_TOOL_NAME)
    def list_tool_artifacts(
        runtime: Runtime,
        query: Annotated[str, Field(max_length=128), "Case-insensitive substring of visible labels or handle; empty lists all."] = "",
        cursor: Annotated[str | None, Field(max_length=80), "Continuation from the previous page; keep query unchanged."] = None,
        limit: Annotated[int, Field(ge=1, le=10, strict=True), "Maximum entries per page (1-10); the character budget may return fewer."] = 10,
    ) -> dict:
        """Find retained tool artifact handles belonging only to this agent in this thread.

        Lists newest first, with bounded, untrusted metadata only, never file contents
        or real locators. This is not upload history and cannot recover evicted handles
        or access another agent's registry. Use next_cursor until null; if
        restart_required is true, restart without a cursor. Searching does not consume
        artifacts. Labels may be truncated; use the exact returned handle in later tools.
        """
        if not isinstance(query, str) or len(query) > 128 or type(limit) is not int or not 1 <= limit <= 10:
            raise ValueError("query must be at most 128 characters and limit an integer from 1 to 10")
        query = query.casefold()
        rows = []
        for entry in reversed(runtime.state.get("tool_artifacts") or []):
            if not isinstance(entry, dict) or not isinstance(entry.get("handle"), str) or not re.fullmatch(r"art_[0-9a-f]{8}", entry["handle"]):
                continue
            row = {"handle": entry["handle"]}
            for field, bound in (("display_name", 128), ("tool_name", 64), ("artifact_type", 32), ("mime_type", 64)):
                value = entry.get(field)
                value = redact_text(value, pii_config) if isinstance(value, str) else ""
                row[field] = escape(value[:bound])
            row["status"] = "consumed" if entry.get("consumed_by") else "available"
            if query and not any(query in str(value).casefold() for value in row.values()):
                continue
            rows.append(row)
        fingerprint = hashlib.sha256(json.dumps([query, rows], ensure_ascii=False).encode("utf-8")).hexdigest()
        offset = 0
        if cursor is not None:
            match = re.fullmatch(r"([0-9a-f]{64}):([0-9]{1,4})", cursor) if isinstance(cursor, str) else None
            if match is None or match[1] != fingerprint or not 0 < int(match[2]) < len(rows):
                return {"artifacts": [], "next_cursor": None, "restart_required": True}
            offset = int(match[2])
        page = {"artifacts": [], "total_count": len(rows), "next_cursor": None, "restart_required": False}
        for index in range(offset, min(offset + limit, len(rows))):
            candidate = {**page, "artifacts": [*page["artifacts"], rows[index]], "next_cursor": f"{fingerprint}:{index + 1}" if index + 1 < len(rows) else None}
            if len(json.dumps(candidate, ensure_ascii=False)) > _PAGE_MAX_CHARS:
                break
            page = candidate
        return page

    return list_tool_artifacts
