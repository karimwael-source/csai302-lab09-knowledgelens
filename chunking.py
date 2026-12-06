# Load the course Markdown guides and split them into word chunks.
import os

LABS = ["lab02", "lab03", "lab04", "lab05", "lab06", "lab07", "lab08"]


def split_sections(text):
    # Return a list of (heading, body_words). Lines starting with '#' inside
    # ``` code fences are code comments, not headings.
    sections = []
    heading = ""
    words = []
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if not in_code and line.startswith("#"):
            sections.append((heading, words))
            heading = line.lstrip("#").strip()
            words = []
        else:
            words.extend(line.split())
    sections.append((heading, words))
    return sections


def chunk_markdown(source, text, size, overlap):
    # Chunk each section separately so a chunk never mixes two headings.
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    step = size - overlap
    chunks = []
    for heading, words in split_sections(text):
        start = 0
        while start < len(words):
            piece = words[start:start + size]
            chunks.append({
                "id": source + "#" + str(len(chunks)),
                "source": source,
                "heading": heading,
                "text": " ".join(piece),
            })
            if start + size >= len(words):
                break
            start += step
    return chunks


def load_chunks(repo_dir, size, overlap):
    # Read every .md file under labs/lab02 .. labs/lab08, sorted for stable ids.
    chunks = []
    for lab in LABS:
        lab_dir = os.path.join(repo_dir, "labs", lab)
        for folder, _, files in sorted(os.walk(lab_dir)):
            for name in sorted(files):
                if not name.endswith(".md"):
                    continue
                path = os.path.join(folder, name)
                source = os.path.relpath(path, repo_dir).replace("\\", "/")
                with open(path, encoding="utf-8") as f:
                    chunks.extend(chunk_markdown(source, f.read(), size, overlap))
    return chunks
