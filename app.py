from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from rag_core import (
    SUPPORTED_EXTENSIONS,
    SimpleVectorIndex,
    build_prompt,
    chunk_documents,
    generate_grounded_answer,
    read_document,
    read_documents,
)


DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


st.set_page_config(
    page_title="大学课程 AI 助手",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_qwen_pipeline(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        trust_remote_code=True,
    )
    return pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=360,
        do_sample=False,
    )


def load_uploaded_documents(uploaded_files) -> list:
    documents = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for uploaded_file in uploaded_files:
            suffix = Path(uploaded_file.name).suffix.lower()
            if suffix not in SUPPORTED_EXTENSIONS:
                continue
            file_path = tmp_path / uploaded_file.name
            file_path.write_bytes(uploaded_file.getvalue())
            documents.append(read_document(file_path))
    return documents


def load_sample_documents() -> list:
    sample_dir = Path("sample_docs")
    if not sample_dir.exists():
        return []
    return read_documents(sample_dir.iterdir())


def answer_with_qwen(question: str, results, model_name: str) -> str:
    prompt = build_prompt(question, results)
    generator = load_qwen_pipeline(model_name)
    output = generator(prompt)[0]["generated_text"]
    return output[len(prompt) :].strip() or output.strip()


with st.sidebar:
    st.header("知识库")
    uploaded_files = st.file_uploader(
        "上传课程资料",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
    )
    use_samples = st.checkbox("使用示例课程资料", value=True)
    chunk_size = st.slider("片段长度", min_value=200, max_value=800, value=360, step=40)
    top_k = st.slider("检索片段数", min_value=1, max_value=8, value=4)

    st.header("回答方式")
    answer_mode = st.radio(
        "生成模式",
        options=["轻量资料归纳", "Qwen 本地模型"],
        index=0,
        help="低配电脑建议使用轻量资料归纳。Qwen 本地模型需要 torch、transformers 和更多内存。",
    )
    model_name = st.text_input("模型名称", value=DEFAULT_MODEL)

st.title("大学课程 AI 助手")
st.caption("上传课程资料，系统会先检索相关片段，再基于资料回答并显示来源。")

documents = []
if use_samples:
    documents.extend(load_sample_documents())
if uploaded_files:
    documents.extend(load_uploaded_documents(uploaded_files))

if not documents:
    st.info("请上传课程资料，或在侧边栏勾选“使用示例课程资料”。")
    st.stop()

chunks = chunk_documents(documents, chunk_size=chunk_size)
index = SimpleVectorIndex(chunks)

metric_left, metric_mid, metric_right = st.columns(3)
metric_left.metric("资料数量", len(documents))
metric_mid.metric("知识片段", len(chunks))
metric_right.metric("支持格式", ", ".join(sorted(SUPPORTED_EXTENSIONS)))

question = st.text_input(
    "输入你的课程问题",
    placeholder="例如：Python 函数有哪些参数类型？",
)

if question:
    results = index.search(question, top_k=top_k)
    if answer_mode == "Qwen 本地模型":
        try:
            with st.spinner("正在加载模型并生成回答，首次运行会比较慢..."):
                answer = answer_with_qwen(question, results, model_name)
        except Exception as exc:
            answer = (
                "Qwen 本地模型暂时不可用，已切换为轻量资料归纳。\n\n"
                f"错误信息：{exc}\n\n"
                f"{generate_grounded_answer(question, results)}"
            )
    else:
        answer = generate_grounded_answer(question, results)

    st.subheader("回答")
    st.write(answer)

    st.subheader("检索来源")
    if not results:
        st.warning("没有找到相关片段。")
    for result in results:
        with st.expander(
            f"{result.chunk.source} · 片段 {result.chunk.id} · 相似度 {result.score:.3f}"
        ):
            st.write(result.chunk.text)
else:
    st.write("可以先试试：")
    st.code("Python 函数有哪些参数类型？\n栈和队列有什么区别？\n为什么 RAG 可以减少幻觉？")
