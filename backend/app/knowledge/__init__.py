"""Knowledge layer: load -> clean -> chunk -> index (+ conflict detection).

Adding a source = dropping a Markdown file with front matter into data/sources/.
Nothing else changes: the loader picks up every *.md file, and source_type /
synthetic / as_of flow through to every citation.
"""
from .index import KnowledgeBase, build_knowledge_base

__all__ = ["KnowledgeBase", "build_knowledge_base"]
