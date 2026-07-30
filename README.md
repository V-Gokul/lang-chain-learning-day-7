# LangChain Learning — Day 7

A hands-on, step-by-step introduction to building a Retrieval-Augmented
Generation (RAG) pipeline with [LangChain](https://python.langchain.com/).
Each numbered script is a self-contained lesson that builds on the one
before it, going from raw files all the way to a traced LLM chain.

## Pipeline overview

| # | Script | Lesson | What it teaches |
|---|--------|--------|------------------|
| 1 | [1_dataingestion.py](1_dataingestion.py) | Data Ingestion | Loading `.txt` and `.pdf` files into LangChain `Document` objects |
| 2 | [2_textspitter.py](2_textspitter.py) | Text Splitting | Chunking long text with `RecursiveCharacterTextSplitter` |
| 3 | [3_embedding.py](3_embedding.py) | Embeddings | Turning text into vectors with a local HuggingFace model |
| 4 | [4_vectorstore.py](4_vectorstore.py) | Vector Store | Indexing, searching, saving/loading a FAISS vector store |
| 5 | [5_retriever.py](5_retriever.py) | Retriever | Wrapping a vector store in LangChain's standard retriever interface |
| 6 | [6_chain.py](6_chain.py) | Chains (LCEL) | Composing `prompt \| model \| output_parser` pipelines |
| 7 | [7_langsmith.py](7_langsmith.py) | LangSmith | Automatic tracing/observability for chain runs |

Read the scripts in order — each one has a `SCENARIO` comment block at the
top explaining what it does and how it connects to the next step.

## Prerequisites

- Python 3.10+
- An [OpenAI API key](https://platform.openai.com/api-keys) (used by lessons 6 & 7)
- (Optional) A [LangSmith API key](https://smith.langchain.com/) for lesson 7's tracing

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/V-Gokul/lang-chain-learning-day-7.git
   cd lang-chain-learning-day-7
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv venv

   # Windows (PowerShell)
   venv\Scripts\Activate.ps1

   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**

   Copy the example file and fill in your own keys:

   ```bash
   cp .env.example .env
   ```

   ```env
   OPENAI_API_KEY=your_openai_api_key

   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=your_langsmith_api_key
   LANGSMITH_PROJECT=simple-rag-app
   ```

   `.env` is git-ignored — never commit real API keys.

## Running the lessons

Run each script individually, in order:

```bash
python 1_dataingestion.py
python 2_textspitter.py
python 3_embedding.py
python 4_vectorstore.py
python 5_retriever.py
python 6_chain.py
python 7_langsmith.py
```

- Lessons 1–5 run fully locally (free HuggingFace embeddings, FAISS) and
  need no API key.
- Lessons 6–7 call the OpenAI API and require `OPENAI_API_KEY` to be set.
- Lesson 7 additionally requires the `LANGSMITH_*` variables to see traces
  at [smith.langchain.com](https://smith.langchain.com/).

## Project structure

```
.
├── 1_dataingestion.py    # Load .txt / .pdf files into Documents
├── 2_textspitter.py      # Split text/Documents into chunks
├── 3_embedding.py        # Text -> vector embeddings
├── 4_vectorstore.py      # Build/search/save/load a FAISS index
├── 5_retriever.py        # Vector store -> LangChain retriever
├── 6_chain.py            # LCEL chain: prompt | model | output_parser
├── 7_langsmith.py        # Automatic tracing with LangSmith
├── sample.txt            # Sample text file used by lessons 1 & 2
├── RTCFR_Framework_for_Better_Prompting.pdf  # Sample PDF used by lesson 1
├── requirements.txt      # Pinned dependencies
├── .env.example          # Template for required environment variables
└── my_vectorestore/      # FAISS index saved by lesson 4 (generated, git-ignored)
```

## Notes

- `my_vectorestore/` and `venv/` are generated locally and git-ignored —
  they're recreated by running the scripts / `pip install`.
- Embeddings use the free, local `all-MiniLM-L6-v2` model from
  `sentence-transformers`, downloaded automatically on first run.
- `FAISS.load_local(...)` in [4_vectorstore.py](4_vectorstore.py) requires
  the `allow_dangerous_deserialization=True` kwarg (not
  `allow_dangerous_code_execution`) — only load index files you created
  or trust, since loading unpickles Python objects.

## License

[MIT](LICENSE)
