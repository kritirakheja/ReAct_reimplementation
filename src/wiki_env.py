"""WikiEnv: the Wikipedia tool environment for the ReAct agent.

Action space (from Yao et al., 2023):
    search[entity]  -> first 5 sentences of the page, or top-5 similar titles
    lookup[keyword] -> next sentence on the current page containing keyword
    finish[answer]  -> terminate the episode with an answer
"""

import re
import time
import wikipedia
import requests

import config
from query_cache import QueryCache

_MAX_RETRIES = 3
_RETRY_BACKOFF = 1.0  # seconds; doubles each attempt


def _call_with_retry(fn, *args, **kwargs):
    """Retry a wikipedia-package call on transient network/response errors.

    The `wikipedia` package parses the MediaWiki API response as JSON
    without checking it actually is JSON, so a rate-limited or otherwise
    malformed response surfaces as requests.exceptions.JSONDecodeError
    rather than one of wikipedia's own exception types."""
    delay = _RETRY_BACKOFF
    for attempt in range(_MAX_RETRIES):
        try:
            return fn(*args, **kwargs)
        except requests.exceptions.RequestException:
            if attempt == _MAX_RETRIES - 1:
                raise
            time.sleep(delay)
            delay *= 2


class WikiEnv:
    def __init__(self, cache_db_path: str = None):
        self._cache = QueryCache(cache_db_path or config.CACHE_DB_PATH)
        self.reset()

    def reset(self):
        """Clear all state. Call between questions."""
        self.page_title = None
        self.sentences = []
        self.lookup_keyword = None
        self.lookup_hits = []
        self.lookup_index = 0

    # ------------------------------------------------------------------ #
    # Actions
    # ------------------------------------------------------------------ #

    def search(self, entity: str) -> str:
        """Load a Wikipedia page. On failure, return the paper's recovery
        format: 'Could not find X. Similar: [...]'.

        Results (including failures) are cached by exact query string, so
        repeated queries never hit the network twice."""
        entity = entity.strip()


        cached = self._cache.get(entity)
        if cached is not None:
            if cached["status"] == "ok":
                return self._load_page(cached["title"], cached["content"])
            self.reset()
            if cached["status"] == "pageerror" and not cached["options"]:
                return f"Could not find {entity}."
            return f"Could not find {entity}. Similar: {cached['options']}."
        try:
            page = _call_with_retry(wikipedia.page, entity, auto_suggest=False)
        except wikipedia.DisambiguationError as e:
            self.reset()
            options = e.options[:5]
            self._cache.set(entity, "disambiguation", options=options)
            return f"Could not find {entity}. Similar: {options}."
        except (wikipedia.PageError, KeyError):
            # KeyError: the `wikipedia` package assumes every page response
            # has a 'fullurl' field; some pages (e.g. certain redirects/stubs)
            # omit it, and the package doesn't guard against that itself.
            self.reset()
            try:
                similar = _call_with_retry(wikipedia.search, entity)[:5]
            except (requests.exceptions.RequestException, wikipedia.WikipediaException):
                # e.g. the search API rejects overly long queries ("Search
                # request is longer than the maximum allowed length").
                similar = []
            self._cache.set(entity, "pageerror", options=similar)
            if not similar:
                return f"Could not find {entity}."
            return f"Could not find {entity}. Similar: {similar}."
        except requests.exceptions.RequestException:
            self.reset()
            return (
                f"Could not find {entity} due to a temporary Wikipedia "
                f"connection error. Try search[{entity}] again."
            )
        except wikipedia.WikipediaException:
            # Catch-all for other MediaWiki API errors (e.g. rejected
            # queries, timeouts) not covered by the specific exceptions
            # above. Skip the similar-title fallback since whatever broke
            # the page lookup (e.g. an overly long query) would likely
            # break a search call on the same entity too.
            self.reset()
            self._cache.set(entity, "pageerror", options=[])
            return f"Could not find {entity}."

        self._cache.set(entity, "ok", title=page.title, content=page.content)
        return self._load_page(page.title, page.content)

    def _load_page(self, title: str, content: str) -> str:
        """Populate page/lookup state from a title+content pair, whether it
        came from a live fetch or a cache hit."""

        self.page_title = title
        self.sentences = self._split_sentences(content)

        self.lookup_keyword = None
        self.lookup_hits = []
        self.lookup_index = 0

        return " ".join(self.sentences[:5])

    def lookup(self, keyword: str) -> str:
        """Stateful Ctrl+F. Same keyword advances the cursor; a new
        keyword rebuilds the hit list and resets it."""
        keyword = keyword.strip()
        if not self.sentences:
            return "No page is currently loaded. Use search[entity] first."

        if keyword.lower() != (self.lookup_keyword or "").lower():
            self.lookup_keyword = keyword
            self.lookup_hits = [
                s for s in self.sentences if keyword.lower() in s.lower()
            ]
            self.lookup_index = 0

        if not self.lookup_hits:
            return f"No results found for {keyword} on page {self.page_title}."
        if self.lookup_index >= len(self.lookup_hits):
            return f"No more results for {keyword} on page {self.page_title}."

        i, n = self.lookup_index, len(self.lookup_hits)
        result = f"(Result {i + 1} / {n}) {self.lookup_hits[i]}"
        self.lookup_index += 1
        return result

    # ------------------------------------------------------------------ #
    # Dispatcher
    # ------------------------------------------------------------------ #

    def step(self, action: str) -> tuple[str, bool]:
        """Execute an action string like 'search[Paris]'.

        Returns (observation, done). Malformed actions return a corrective
        observation instead of raising, so the agent can retry.
        """
        action = action.strip()
        action = action.rstrip(" \t\n.!?")
        match = re.match(r"^(search|lookup|finish)\[(.*)\]$", action, re.DOTALL | re.IGNORECASE)
        if not match:
            return (
                f"Invalid action: {action}. Valid actions are "
                "search[entity], lookup[keyword], finish[answer].",
                False,
            )
        verb, arg = match.group(1).lower(), match.group(2)
        if verb == "search":
            return self.search(arg), False
        if verb == "lookup":
            return self.lookup(arg), False
        return arg, True  # finish

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Simple sentence splitter. Strips '== Section ==' headers, then
        splits on ./!/? followed by whitespace and a capital letter.
        Known limitation: splits on abbreviations like 'Dr. Smith'."""
        text = re.sub(r"==+[^=]+==+", "", text)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
        return [p.strip() for p in parts if p.strip()]
