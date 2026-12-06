"""Load the Markdown guides and cut them into small passages (chunks).

Each chunk is a plain dict:
    {"id": "lab03.md#4", "source": "data/guides/lab03.md", "heading": "...", "text": "..."}
"""

from pathlib import Path


def load_guides(folder="data/guides"):
    """Return a list of (path, text) pairs, one for every .md file in the folder."""
    files = sorted(Path(folder).glob("*.md"))
    return [(f.as_posix(), f.read_text(encoding="utf-8")) for f in files]


def split_sections(text):
    """Cut a Markdown file at its headings and return (heading, body) pairs.

    Lines inside ``` code blocks are never treated as headings, because a
    Python comment there also starts with '#'.
    """
    sections = []
    heading = ""
    body = []
    in_code = False

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code

        if line.startswith("#") and not in_code:
            sections.append((heading, "\n".join(body)))
            heading = line.lstrip("#").strip()
            body = []
        else:
            body.append(line)

    sections.append((heading, "\n".join(body)))
    return sections


def chunk_document(path, text, size=100, overlap=20):
    """Split one document into chunks of `size` words that share `overlap` words.

    Chunks never cross a heading, so every chunk keeps the heading it came from.
    Sections with no words are skipped, so no empty chunk is ever made.
    """
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be between 0 and size - 1")

    name = Path(path).name
    step = size - overlap
    chunks = []

    for heading, body in split_sections(text):
        words = body.split()
        start = 0
        while start < len(words):
            piece = words[start:start + size]
            chunks.append({
                "id": f"{name}#{len(chunks) + 1}",
                "source": path,
                "heading": heading,
                "text": " ".join(piece),
            })
            if start + size >= len(words):
                break  # this piece already reached the end of the section
            start += step

    return chunks


def chunk_all(folder="data/guides", size=100, overlap=20):
    """Load every guide in the folder and return all of their chunks in one list."""
    chunks = []
    for path, text in load_guides(folder):
        chunks.extend(chunk_document(path, text, size, overlap))
    return chunks
