"""Parse supported document formats into provenance-aware chunks and relationships."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Iterable

from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from pptx import Presentation

from isthmus.embeddings import EmbeddingProvider, token_limit
from isthmus.ingestion import (
    NoExtractableTextError,
    _qualifies_relationships,
    _require_sector,
    _source_identity,
    _split_text,
    parse_pdf_bytes,
)
from isthmus.models import Chunk, Document, Relationship, RelationshipType


@dataclass(frozen=True, slots=True)
class _Block:
    content: str
    location: str
    kind: str
    headings: tuple[str, ...] = ()
    heading: bool = False


def parse_document_bytes(
    content: bytes,
    filename: str,
    sector_id: str,
    max_words_per_chunk: int = 300,
    *,
    embedding_provider: EmbeddingProvider | None = None,
) -> tuple[Document, tuple[Chunk, ...], tuple[Relationship, ...]]:
    """Parse supported file bytes into a document, chunks, and structural relationships."""
    path = Path(filename)
    suffix = path.suffix.casefold()
    if max_words_per_chunk < 1:
        raise ValueError("max_words_per_chunk must be positive")
    _require_sector(sector_id)
    if suffix == ".pdf":
        return parse_pdf_bytes(content, filename, sector_id, max_words_per_chunk, embedding_provider=embedding_provider)
    if suffix in (".txt", ".md"):
        text = content.decode("utf-8-sig")
        blocks = _text_blocks(text, markdown=suffix == ".md")
    elif suffix == ".docx":
        blocks = _docx_blocks(content)
    elif suffix == ".pptx":
        blocks = _pptx_blocks(content)
    elif suffix == ".xlsx":
        blocks = _xlsx_blocks(content)
    else:
        raise ValueError(f"Unsupported document format: {suffix or '(none)'}")
    document_id, revision_id = _source_identity(BytesIO(content))
    document = Document(document_id, path.stem, sector_id, revision_id)
    chunks: list[Chunk] = []
    relationships: list[Relationship] = []
    headings: dict[tuple[str, ...], str] = {}
    budget = token_limit(embedding_provider) if embedding_provider is not None else None
    for block in blocks:
        for part in _split_text(block.content, max_words_per_chunk, budget):
            number = len(chunks) + 1
            chunk = Chunk(
                id=f"{document_id}:c{number}",
                document_id=document_id,
                sector_id=sector_id,
                content=part,
                sequence_number=number,
                section_id=" / ".join(block.headings),
                heading_path=block.headings,
                source_location=block.location,
                chunk_type=block.kind,
                content_hash=hashlib.sha256(part.encode("utf-8")).hexdigest(),
            )
            parent_path = block.headings[:-1] if block.heading else block.headings
            parent_id = headings.get(parent_path)
            if parent_id:
                relationships.extend((
                    Relationship(parent_id, chunk.id, RelationshipType.CHILD),
                    Relationship(chunk.id, parent_id, RelationshipType.PARENT),
                ))
            if block.heading:
                headings[block.headings] = chunk.id
            if chunks:
                relationships.extend((
                    Relationship(chunks[-1].id, chunk.id, RelationshipType.NEXT),
                    Relationship(chunk.id, chunks[-1].id, RelationshipType.PREVIOUS),
                ))
            chunks.append(chunk)
    if not chunks:
        raise NoExtractableTextError(f"{path.name} contains no extractable text.")
    relationships.extend(_qualifies_relationships(chunks))
    return document, tuple(chunks), tuple(relationships)


def _text_blocks(text: str, *, markdown: bool) -> Iterable[_Block]:
    """Yield text and Markdown paragraphs and headings with line locations."""
    headings: list[str] = []
    paragraph: list[str] = []
    start = 1
    for number, line in enumerate(text.splitlines(), start=1):
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line) if markdown else None
        if match or not line.strip():
            if paragraph:
                yield _Block("\n".join(paragraph), f"line {start}", "paragraph", tuple(headings))
                paragraph = []
            if match:
                level, title = len(match.group(1)), match.group(2)
                headings = headings[:level - 1]
                headings.append(title)
                yield _Block(title, f"line {number}", "heading", tuple(headings), True)
        else:
            if not paragraph:
                start = number
            paragraph.append(line)
    if paragraph:
        yield _Block("\n".join(paragraph), f"line {start}", "paragraph", tuple(headings))


def _docx_blocks(content: bytes) -> Iterable[_Block]:
    """Yield DOCX paragraphs and table rows with heading paths and block locations."""
    document = DocxDocument(BytesIO(content))
    headings: list[str] = []
    for position, item in enumerate(document.iter_inner_content(), start=1):
        location = f"document block {position}"
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if not text:
                continue
            match = re.match(r"Heading (\d+)$", item.style.name or "", re.IGNORECASE)
            if match:
                level = int(match.group(1))
                headings = headings[:level - 1]
                headings.append(text)
                yield _Block(text, location, "heading", tuple(headings), True)
            else:
                yield _Block(text, location, "paragraph", tuple(headings))
        elif isinstance(item, Table):
            rows = [[cell.text for cell in row.cells] for row in item.rows]
            for row_number, record in enumerate(_table_records(rows), start=1):
                yield _Block(json.dumps(record, ensure_ascii=False), f"{location}, row {row_number}", "table_row", tuple(headings))


def _pptx_blocks(content: bytes) -> Iterable[_Block]:
    """Yield PowerPoint slide text and table rows with slide and shape locations."""
    presentation = Presentation(BytesIO(content))
    for slide_number, slide in enumerate(presentation.slides, start=1):
        headings = (slide.shapes.title.text.strip(),) if slide.shapes.title and slide.shapes.title.text.strip() else ()
        for shape_number, shape in enumerate(slide.shapes, start=1):
            location = f"slide {slide_number}, shape {shape_number}"
            if shape.has_table:
                rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
                for row_number, record in enumerate(_table_records(rows), start=1):
                    yield _Block(json.dumps(record, ensure_ascii=False), f"{location}, row {row_number}", "table_row", headings)
            elif shape.has_text_frame and shape.text.strip():
                yield _Block(shape.text, location, "slide", headings)


def _header_row(rows: list[list[str]]) -> int | None:
    """Find the first row with two distinct values (skipping titles), else the first non-blank row."""
    for position, row in enumerate(rows):
        if len({value.strip() for value in row if value.strip()}) >= 2:
            return position
    return next((position for position, row in enumerate(rows) if any(value.strip() for value in row)), None)


def _header_names(header: list[str], columns: Iterable[str]) -> list[str]:
    """Name each column, falling back to its label when the header is blank or repeated."""
    cleaned = [value.strip() for value in header]
    names: list[str] = []
    for value, column in zip(cleaned, columns):
        name = value or column
        if value and cleaned.count(value) > 1:
            name = f"{value} ({column})"
        while name in names:
            name = f"{name} ({column})"
        names.append(name)
    return names


def _table_records(rows: list[list[str]]) -> list[list[str] | dict[str, str]]:
    """Label rows below the header with column names; leave other rows as value lists."""
    header = _header_row(rows)
    records: list[list[str] | dict[str, str]] = []
    for position, row in enumerate(rows):
        if header is None or position <= header or not any(value.strip() for value in row):
            records.append(row)
            continue
        labels = [f"column {number}" for number in range(1, max(len(row), len(rows[header])) + 1)]
        padded = rows[header] + [""] * (len(labels) - len(rows[header]))
        records.append(dict(zip(_header_names(padded, labels), row)))
    return records


def _xlsx_blocks(content: bytes) -> Iterable[_Block]:
    """Yield non-empty spreadsheet rows, labeled by column header, with worksheet and row locations."""
    workbook = load_workbook(BytesIO(content), read_only=True, data_only=True)
    try:
        for sheet in workbook.worksheets:
            rows = []
            for row_number, row in enumerate(sheet.iter_rows(), start=1):
                cells = {cell.column: (cell.coordinate, str(cell.value)) for cell in row if cell.value is not None}
                if cells:
                    rows.append((row_number, cells))
            if not rows:
                continue
            width = max(max(cells) for _, cells in rows)
            table = [[cells.get(column, ("", ""))[1] for column in range(1, width + 1)] for _, cells in rows]
            header = _header_row(table)
            names = [] if header is None else _header_names(
                table[header], [get_column_letter(column) for column in range(1, width + 1)]
            )
            for position, (row_number, cells) in enumerate(rows):
                values = {
                    (names[column - 1] if header is not None and position > header else coordinate): value
                    for column, (coordinate, value) in cells.items()
                }
                yield _Block(json.dumps(values, ensure_ascii=False), f"sheet {sheet.title}, row {row_number}", "spreadsheet_row", (sheet.title,))
    finally:
        workbook.close()
