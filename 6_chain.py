# ============================================================
# LESSON 6: CHAINS (LCEL - LangChain Expression Language)
# ============================================================
# SCENARIO:
#   A "chain" links pieces together into a pipeline: take some input,
#   transform it, pass it to the next step, and so on until you get
#   a final output. LCEL lets you build a chain just by using the `|`
#   (pipe) operator, similar to Unix pipes:
#
#       prompt | model | output_parser
#
#   meaning: "fill in the prompt template -> send it to the LLM ->
#   parse the LLM's reply into a plain string".
#
#   This is the final step that ties the whole RAG pipeline together:
#   1. Load -> 2. Split -> 3. Embed -> 4. Store -> 5. Retrieve -> [6. Chain: ask the LLM]
#
#   NOTE: this specific example doesn't use the retriever from lesson 5
#   yet - it's a minimal example of the prompt -> model -> parser chain
#   in isolation. A full RAG chain would insert retrieved context into
#   the prompt before this step.
#
# WHAT THIS FILE DEMONSTRATES:
#   - Building a 3-stage LCEL chain: prompt | model | output_parser
#   - Filling a prompt template's {placeholders} with chain.invoke()
#   - Reusing the same model to build a second, differently-purposed chain

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()  # reads variables from the .env file (e.g. OPENAI_API_KEY) into the environment

api_key = os.getenv("OPENAI_API_KEY")
# 1. Prompt: a template with a blank {topic} to fill in
prompt= ChatPromptTemplate.from_template("Explain the topic {topic} in one simple sentence" )

# 2. Model: the OpenAI chat model
# This calls OpenAI's API (unlike the free local HuggingFace embeddings
# in earlier lessons) - requires a valid OPENAI_API_KEY with credits.
model = ChatOpenAI(model="gpt-4o-mini",api_key=api_key)

## 3. Output parser: turn the model's reply into plain text
# Without this, chain.invoke() would return a full AIMessage object;
# StrOutputParser() extracts just the .content string.
output_parser = StrOutputParser()

print("All three pieces are ready!")

# LCEL: the `|` operator connects the output of each step to the input
# of the next, producing a single Runnable you can .invoke() end-to-end.
chain = prompt | model | output_parser

print("Chain created successfully.")

answer = chain.invoke({"topic":"langchain"})  # fills {topic} -> sends to model -> parses reply
print ("Answer from the chain:", answer)



tip_prompt = ChatPromptTemplate.from_template(
    "Give one short, friendly tip for a beginner learning {skill}."
)

# Chains are reusable/composable: this second chain reuses the same
# `model` and `output_parser` instances with a different prompt.
tip_chain = tip_prompt | model | output_parser

print(tip_chain.invoke({"skill": "Python"}))

# NEXT STEP: How do we know what's actually happening inside a chain -
# what prompt was sent, how long it took, how many tokens it used?
# LangSmith gives you tracing/observability for chains like this one.
# See 7_langsmith.py
