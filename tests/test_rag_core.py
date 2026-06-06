from rag_core import (
    Document,
    SimpleVectorIndex,
    chunk_documents,
    generate_grounded_answer,
    tokenize,
)


def test_tokenize_keeps_chinese_characters_and_english_words():
    assert tokenize("Python 函数参数") == ["python", "函", "数", "参", "数"]


def test_search_returns_relevant_chunk():
    docs = [
        Document(source="python.md", text="Python 函数包括位置参数、默认参数和关键字参数。"),
        Document(source="data.md", text="队列是先进先出的线性结构。"),
    ]
    chunks = chunk_documents(docs, chunk_size=80, overlap=10)
    index = SimpleVectorIndex(chunks)

    results = index.search("函数参数有哪些", top_k=1)

    assert results
    assert results[0].chunk.source == "python.md"


def test_grounded_answer_contains_source():
    docs = [Document(source="rag.md", text="RAG 先检索资料，再基于资料生成回答，可以减少幻觉。")]
    chunks = chunk_documents(docs, chunk_size=80, overlap=10)
    results = SimpleVectorIndex(chunks).search("RAG 为什么减少幻觉", top_k=1)

    answer = generate_grounded_answer("RAG 为什么减少幻觉", results)

    assert "来源" in answer
    assert "rag.md" in answer
