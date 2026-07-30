# ============================================================
# LESSON 5: RETRIEVER
# ============================================================
# SCENARIO:
#   A "retriever" is a standard LangChain interface that wraps a
#   vector store (or any search mechanism) behind a single method:
#   retriever.invoke(query) -> list[Document]. Wrapping the vector
#   store this way lets it plug directly into LCEL chains (lesson 6)
#   without every chain needing to know it's "FAISS" underneath -
#   you could swap FAISS for Pinecone/Chroma/etc. later with no other
#   code changes.
#
#   Pipeline so far: 1. Load -> 2. Split -> 3. Embed -> 4. Store -> [5. Retrieve] -> 6. Chain
#
# WHAT THIS FILE DEMONSTRATES:
#   - Turning a vector store into a retriever with .as_retriever()
#   - Using the retriever to fetch the top-k relevant chunks for a question

#step 1 build a vector store
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

texts=[
    "LangChain is an LLM framework.",
    "Python is a programming language.",
    "Dog is a domestic animal.",
    "Cats are also domestic animals.",
    "winter is a season.",
    "Summer is also a season.",
    "Streamlit is a framework for building web apps.",
    "LangChain is a framework for building applications with LLMs.",
]

embeddings= HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore= FAISS.from_texts(texts,embeddings)

print("Vectorstore created successfully.")

#step 2 Create a retriever from the vectorstore
# as_retriever() wraps vectorstore.similarity_search() behind the
# standard Retriever interface used throughout LangChain (LCEL, agents, etc).
retriever= vectorstore.as_retriever(search_kwargs={"k":3}) #k=3 means we want the top 3 results
print("Retriever created successfully.")

#step 3 Ask a question
question = "list of Frameworks"
results= retriever.invoke(question)  # same idea as similarity_search(), but via the standard interface
print("Top matches for the question:")
for r in results:
    print('-', r.page_content)

# NEXT STEP: Retrieved chunks are only useful once we feed them to an
# LLM to actually generate an answer. Lesson 6 introduces LCEL chains
# (prompt | model | output_parser) which is how retrieved context gets
# combined with a question and sent to the LLM. See 6_chain.py
