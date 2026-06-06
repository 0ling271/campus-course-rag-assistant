from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


@dataclass(frozen=True)
class Document:
    source: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: int
    source: str
    text: str


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


def read_document(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"不支持的文件类型: {path.suffix}")

    if suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="ignore")
    elif suffix == ".pdf":
        text = _read_pdf(path)
    else:
        text = _read_docx(path)

    return Document(source=path.name, text=normalize_text(text))


def read_documents(paths: Iterable[Path]) -> list[Document]:
    docs: list[Document] = []
    for path in paths:
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            doc = read_document(path)
            if doc.text.strip():
                docs.append(doc)
    return docs


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 360,
    overlap: int = 80,
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 必须大于等于 0 且小于 chunk_size")

    chunks: list[Chunk] = []
    chunk_id = 1

    for document in documents:
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", document.text) if p.strip()]
        text = "\n".join(paragraphs) if paragraphs else document.text
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append(Chunk(id=chunk_id, source=document.source, text=piece))
                chunk_id += 1
            if end >= len(text):
                break
            start = end - overlap

    return chunks


class SimpleVectorIndex:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.chunk_tokens = [tokenize(chunk.text) for chunk in chunks]
        self.term_frequencies = [Counter(tokens) for tokens in self.chunk_tokens]
        self.idf = self._build_idf(self.chunk_tokens)
        self.chunk_norms = [self._norm(tf) for tf in self.term_frequencies]

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        query_tf = Counter(query_tokens)
        query_norm = self._norm(query_tf)
        if query_norm == 0:
            return []

        results: list[SearchResult] = []
        for idx, chunk_tf in enumerate(self.term_frequencies):
            chunk_norm = self.chunk_norms[idx]
            if chunk_norm == 0:
                continue
            score = self._dot(query_tf, chunk_tf) / (query_norm * chunk_norm)
            if score > 0:
                results.append(SearchResult(chunk=self.chunks[idx], score=score))

        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]

    def _build_idf(self, token_lists: list[list[str]]) -> dict[str, float]:
        doc_frequency: defaultdict[str, int] = defaultdict(int)
        for tokens in token_lists:
            for token in set(tokens):
                doc_frequency[token] += 1

        total = max(len(token_lists), 1)
        return {
            token: math.log((1 + total) / (1 + frequency)) + 1
            for token, frequency in doc_frequency.items()
        }

    def _weight(self, token: str, count: int) -> float:
        return math.log(1 + count) * self.idf.get(token, 1.0)

    def _dot(self, left: Counter[str], right: Counter[str]) -> float:
        score = 0.0
        for token, left_count in left.items():
            right_count = right.get(token, 0)
            if right_count:
                score += self._weight(token, left_count) * self._weight(token, right_count)
        return score

    def _norm(self, terms: Counter[str]) -> float:
        return math.sqrt(sum(self._weight(token, count) ** 2 for token, count in terms.items()))


def generate_grounded_answer(question: str, results: list[SearchResult]) -> str:
    if not results:
        return "我没有在课程资料中检索到足够相关的内容。建议补充资料，或换一种更具体的问法。"

    selected_sentences: list[str] = []
    query_tokens = set(tokenize(question))

    for result in results:
        sentences = split_sentences(result.chunk.text)
        ranked = sorted(
            sentences,
            key=lambda sentence: len(query_tokens.intersection(tokenize(sentence))),
            reverse=True,
        )
        for sentence in ranked[:2]:
            cleaned = sentence.strip()
            if cleaned and cleaned not in selected_sentences:
                selected_sentences.append(cleaned)
        if len(selected_sentences) >= 5:
            break

    evidence = "\n".join(f"- {sentence}" for sentence in selected_sentences[:5])
    sources = ", ".join(
        f"{item.chunk.source}#片段{item.chunk.id}" for item in results[:3]
    )

    return (
        "根据检索到的课程资料，可以这样回答：\n\n"
        f"{evidence}\n\n"
        f"来源：{sources}\n\n"
        "提示：这是基于资料片段的归纳结果，考试或作业前建议回到原文核对。"
    )


def build_prompt(question: str, results: list[SearchResult]) -> str:
    context = "\n\n".join(
        f"[来源: {item.chunk.source}#片段{item.chunk.id}]\n{item.chunk.text}"
        for item in results
    )
    return (
        "你是大学课程 AI 助手。请只根据给定资料回答问题。"
        "如果资料不足，请明确说明资料不足。回答要简洁，并列出来源。\n\n"
        f"资料：\n{context}\n\n"
        f"问题：{question}\n\n"
        "回答："
    )


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens = re.findall(r"[\u4e00-\u9fff]|[a-z0-9_]+", lowered)
    return [token for token in tokens if token.strip()]


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？!?；;])\s*|\n+", text)
    return [part.strip() for part in parts if part.strip()]


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("读取 PDF 需要安装 pypdf") from exc

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def _read_docx(path: Path) -> str:
    try:
        from docx import Document as DocxDocument
    except ImportError as exc:
        raise RuntimeError("读取 DOCX 需要安装 python-docx") from exc

    document = DocxDocument(str(path))
    return "\n".join(paragraph.text for paragraph in document.paragraphs)
