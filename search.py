"""
Web search via Exa for current or uncertain factual information.

Uses type=auto with highlights for token-efficient excerpts. Optional
max_age_hours tightens freshness when the model requests live data.
"""

from __future__ import annotations

import os

from exa_py import Exa

DEFAULT_NUM_RESULTS = 8
DEFAULT_SEARCH_TYPE = "auto"


class ExaSearch:
    def __init__(
        self,
        *,
        num_results: int | None = None,
        search_type: str | None = None,
    ):
        api_key = os.environ.get("EXA_API_KEY")
        self._exa = Exa(api_key=api_key) if api_key else None
        self.num_results = num_results or int(
            os.getenv("EXA_NUM_RESULTS", str(DEFAULT_NUM_RESULTS))
        )
        self.search_type = search_type or os.getenv(
            "EXA_SEARCH_TYPE", DEFAULT_SEARCH_TYPE
        )

    @property
    def enabled(self) -> bool:
        return self._exa is not None

    def search(self, query: str, *, fresh: bool = False) -> str:
        if not self._exa:
            return "Web search is not available (EXA_API_KEY not set)."

        contents: dict = {"highlights": True}
        if fresh:
            contents["max_age_hours"] = int(os.getenv("EXA_FRESH_MAX_AGE_HOURS", "1"))

        try:
            response = self._exa.search(
                query.strip(),
                type=self.search_type,
                num_results=self.num_results,
                contents=contents,
            )
        except Exception as exc:
            return f"Web search error: {exc}"

        return _format_results(response)


def _format_results(response) -> str:
    blocks: list[str] = []
    for i, result in enumerate(response.results, 1):
        title = result.title or "Untitled"
        url = result.url or ""
        lines = [f"[{i}] {title}", f"    {url}"]
        highlights = getattr(result, "highlights", None) or []
        for excerpt in highlights[:4]:
            lines.append(f"    - {excerpt}")
        if not highlights and getattr(result, "text", None):
            text = result.text.strip()
            if len(text) > 600:
                text = text[:600] + "..."
            lines.append(f"    {text}")
        blocks.append("\n".join(lines))

    if not blocks:
        return "No web results found for that query."

    return "Web search results (use for factual grounding; cite sources briefly if helpful):\n\n" + (
        "\n\n".join(blocks)
    )
