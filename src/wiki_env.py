
"""WikiEnv: the Wikipedia tool environment for the ReAct agent.

Action space (from Yao et al., 2023):
    search[entity]  -> first 5 sentences of the page, or top-5 similar titles
    lookup[keyword] -> next sentence on the current page containing keyword
    finish[answer]  -> terminate the episode with an answer
"""

import re
import wikipedia


class WikiEnv:
    def __init__(self):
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
        format: 'Could not find X. Similar: [...]'."""
        entity = entity.strip()
        try:
            page = wikipedia.page(entity, auto_suggest=False)
        except wikipedia.DisambiguationError as e:
            self.reset()
            return f"Could not find {entity}. Similar: {e.options[:5]}."
        except wikipedia.PageError:
            self.reset()
            similar = wikipedia.search(entity)
            if not similar:
                return f"Could not find {entity}."
            return f"Could not find {entity}. Similar: {similar[:5]}."

        self.page_title = page.title
        self.sentences = self._split_sentences(page.content)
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
        match = re.match(r"^(search|lookup|finish)\[(.*)\]$", action, re.DOTALL)
        if not match:
            return (
                f"Invalid action: {action}. Valid actions are "
                "search[entity], lookup[keyword], finish[answer].",
                False,
            )
        verb, arg = match.group(1), match.group(2)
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
