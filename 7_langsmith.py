# ============================================================
# LESSON 7: LANGSMITH (Tracing & Observability)
# ============================================================
# SCENARIO:
#   Once chains get more complex (multiple steps, retries, retrieval,
#   tool calls...), it becomes hard to debug just by reading print()
#   statements. LangSmith is LangChain's observability platform: it
#   records ("traces") every step of a chain run - inputs, outputs,
#   latency, token usage, errors - and shows them in a web dashboard
#   at https://smith.langchain.com.
#
#   Tracing is enabled purely through environment variables (see
#   .env.example): LANGSMITH_TRACING=true, LANGSMITH_API_KEY, and
#   LANGSMITH_PROJECT. No code changes to the chain itself are needed -
#   this is the same prompt | model | output_parser pattern as lesson 6,
#   it just gets automatically traced because those env vars are set.
#
# WHAT THIS FILE DEMONSTRATES:
#   - That any LCEL chain is automatically traced to LangSmith once
#     LANGSMITH_TRACING=true is set in the environment

from dotenv import load_dotenv
import os

load_dotenv()  # loads OPENAI_API_KEY and LANGSMITH_* variables from .env

api_key = os.getenv("OPENAI_API_KEY")


# Run a LangChain chain — it is traced automatically

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Explain {topic} in one simple sentence.")
model = ChatOpenAI(model="gpt-4o-mini",api_key=api_key)
chain = prompt | model | StrOutputParser()

# This run is automatically recorded in LangSmith.
# Because LANGSMITH_TRACING=true (from .env), LangChain sends a trace
# of this invoke() call - the prompt, the raw model response, timing,
# and token usage - to the LANGSMITH_PROJECT dashboard. No extra code
# needed beyond the env vars.
print(chain.invoke({"topic": "LangSmith"}))

# END OF PIPELINE:
# 1. Load (1_dataingestion.py)   -> read raw files into Documents
# 2. Split (2_textspitter.py)    -> break Documents into small chunks
# 3. Embed (3_embedding.py)      -> turn chunks into vectors
# 4. Store (4_vectorstore.py)    -> index vectors in FAISS, save/load
# 5. Retrieve (5_retriever.py)   -> fetch top-k relevant chunks for a query
# 6. Chain (6_chain.py)          -> combine prompt + LLM + parser (LCEL)
# 7. Observe (7_langsmith.py)    -> trace/debug chain runs in LangSmith
#
# A full RAG app would combine ALL of these: retrieve relevant chunks
# for the user's question, inject them into the prompt as context,
# then let the chain generate a grounded answer - with LangSmith
# tracing every run for debugging.
