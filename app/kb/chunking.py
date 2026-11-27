import re
from collections.abc import Iterator

from langchain_text_splitters import RecursiveCharacterTextSplitter

_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")
_FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})(.*)$")
_PIPE = re.compile(r"(?<!\\)\|")
_SEPARATOR = re.compile(r":?-{3,}:?")
_SENTENCE_END = re.compile(r"""[。！？!?…]+[”’」』）"']*|\.(?=\s|$)|\n""")


def _fenced_lines(markdown: str) -> Iterator[tuple[str, bool]]:
    fence = ""
    for line in markdown.splitlines():
        match = _FENCE.match(line)
        if fence:
            yield line, True
            if match and match[1][0] == fence[0] and len(match[1]) >= len(fence) and not match[2].strip():
                fence = ""
        elif match:
            fence = match[1]
            yield line, True
        else:
            yield line, False


def split_sections(markdown: str) -> Iterator[tuple[tuple[str, ...], str]]:
    """Keep heading ancestry and preserve body lines, including fenced Markdown."""
    headings: list[tuple[int, str]] = []
    lines: list[str] = []
    for line, fenced in _fenced_lines(markdown):
        heading = None if fenced else _HEADING.match(line)
        if heading is None:
            lines.append(line)
            continue
        if body := "\n".join(lines).strip():
            yield tuple(title for _, title in headings), body
        lines.clear()
        level = len(heading[1])
        while headings and headings[-1][0] >= level:
            headings.pop()
        title = re.sub(r"[ \t]+#+$", "", heading[2]).strip()
        headings.append((level, title))
    if body := "\n".join(lines).strip():
        yield tuple(title for _, title in headings), body


def _cells(line: str) -> list[str]:
    line = line.strip()
    if not _PIPE.search(line):
        return []
    parts = _PIPE.split(line)
    return [cell.strip() for cell in parts[int(not parts[0]):len(parts) - int(not parts[-1])]]


def split_blocks(markdown: str) -> Iterator[tuple[str, list[str]]]:
    """Yield prose and actual Markdown tables in reading order."""
    lines = list(_fenced_lines(markdown))
    prose: list[str] = []
    index = 0
    while index < len(lines):
        line, fenced = lines[index]
        if not fenced and index + 1 < len(lines) and not lines[index + 1][1]:
            header = _cells(line)
            rule = _cells(lines[index + 1][0])
            if header and len(header) == len(rule) and all(_SEPARATOR.fullmatch(cell) for cell in rule):
                if text := "\n".join(prose).strip():
                    yield text, []
                prose.clear()
                table_header = line + "\n" + lines[index + 1][0]
                index += 2
                rows = []
                while index < len(lines) and not lines[index][1] and _cells(lines[index][0]):
                    rows.append(lines[index][0])
                    index += 1
                yield table_header, rows or [""]
                continue
        prose.append(line)
        index += 1
    if text := "\n".join(prose).strip():
        yield text, []


def split_table(header: str, rows: list[str], max_rows: int, max_chars: int) -> Iterator[str]:
    group: list[str] = []
    length = len(header)
    for row in rows:
        if group and (len(group) >= max_rows or length + len(row) + 1 > max_chars):
            yield "\n".join([header, *group])
            group.clear()
            length = len(header)
        group.append(row)
        length += len(row) + 1
    yield "\n".join([header, *group]).rstrip()


def split_prose(text: str, chunk_size: int, overlap: int) -> Iterator[tuple[str, bool]]:
    if len(text) <= chunk_size:
        yield text, False
        return
    # Reserve room for overlap. At least one character remains for new content.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size - overlap,
        chunk_overlap=0,
        keep_separator="end",
        separators=[r"\n\n", r"\n", r"[。！？!?…][”’」』）]?", r"\.(?=\s|$)", r"[,，；;、]", r" ", ""],
        is_separator_regex=True,
    )
    previous = ""
    starts_on_boundary = True
    cursor = 0
    for piece in splitter.split_text(text):
        start = text.index(piece, cursor)
        next_starts_on_boundary = (
            not previous or "\n" in text[cursor:start]
            or any(match.end() == len(previous) for match in _SENTENCE_END.finditer(previous))
        )
        ends = [match.end() for match in _SENTENCE_END.finditer(previous)]
        prefix = ""
        if ends:
            end = ends[-1]
            starts = ([0] if starts_on_boundary else []) + ends[:-1]
            prefix = next((previous[start:end].strip() for start in starts if end - start <= overlap), "")
        if len(prefix) + len(piece) + 1 > chunk_size:
            prefix = ""
        yield f"{prefix}\n{piece}" if prefix else piece, bool(prefix)
        cursor = start + len(piece)
        starts_on_boundary = next_starts_on_boundary
        previous = piece
