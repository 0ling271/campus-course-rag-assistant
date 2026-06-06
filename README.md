# 大学课程 AI 助手

一个面向普通大二学生的轻量 RAG 问答项目。它可以读取课程资料，先检索相关片段，再基于检索结果回答问题并给出来源。

## 项目特点

- 支持 `.txt`、`.md`、`.pdf`、`.docx` 课程资料
- 默认使用轻量检索增强生成，不需要 GPU
- 可选接入 `Qwen/Qwen2.5-0.5B-Instruct` 或 `Qwen/Qwen3-0.6B`
- 使用 Streamlit 提供网页界面
- 内置示例课程资料，下载依赖后即可运行

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

打开 Streamlit 显示的本地网址后，可以直接点击“使用示例课程资料”，也可以上传自己的课程 PDF、笔记或实验文档。

## 如何使用自己的资料

1. 准备课程资料，例如讲义、课堂笔记、实验指导书。
2. 在网页侧边栏上传文件，或把资料放到 `sample_docs/` 目录。
3. 点击“构建知识库”。
4. 输入课程问题，例如“Python 函数参数有哪些类型？”。
5. 查看回答和引用来源。

## 可选：使用 Qwen 小模型

默认模式适合低配电脑。如果你有较好的电脑或 Colab，可以安装：

```powershell
pip install torch transformers accelerate
```

然后在网页侧边栏选择“Qwen 本地模型”。第一次加载会下载模型，耗时较长。

推荐模型：

- `Qwen/Qwen2.5-0.5B-Instruct`
- `Qwen/Qwen3-0.6B`

## 项目结构

```text
.
├── app.py                 # Streamlit 网页入口
├── rag_core.py            # 文档读取、切分、检索、回答生成
├── requirements.txt       # 基础依赖
├── PROJECT_REPORT.md      # 项目报告模板
├── LEARNING_PLAN.md       # 4 周学习计划
├── sample_docs/           # 示例课程资料
└── tests/                 # 轻量测试
```

## 简历写法

基于开源大模型与 RAG 实现课程知识问答系统，支持课程文档上传、知识库构建、相关片段检索、来源引用和可选 Qwen 小模型生成，降低模型幻觉并提升课程资料问答的可追溯性。

## 开源许可证

本项目使用 MIT License 开源。
