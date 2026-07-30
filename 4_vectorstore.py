# ============================================================
# LESSON 4: VECTOR STORE
# ============================================================
# SCENARIO:
#   Now that we can turn text into vectors (lesson 3), we need a place
#   to STORE all those vectors and quickly SEARCH them for the ones
#   closest in meaning to a new query. That's exactly what a vector
#   store (a.k.a. vector database) does. FAISS is a fast, free,
#   local-only vector store from Meta - great for learning/small apps
#   (no server or account needed, unlike Pinecone/Chroma Cloud/etc).
#
#   Pipeline so far: 1. Load -> 2. Split -> 3. Embed -> [4. Store] -> ...
#
# WHAT THIS FILE DEMONSTRATES:
#   - Building a FAISS vector store directly from raw texts
#   - similarity_search(): find the top-k closest chunks to a query
#   - Saving the index to disk and reloading it later (so you don't
#     have to re-embed everything every time you run your app)

#Step1 Prepare some text and the embedding model

from langchain_huggingface import HuggingFaceEmbeddings

#our small knowledge base (a list of sentences)
texts=[
    "LangChain is an LLM framework.",
    "Python is a programming language.",
    "Dog is a domestic animal.",
    "Cats are also domestic animals.",
    "winter is a season.",
    "Summer is also a season.",
]

#free local embedding model
embeddings= HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
print("Embedding model loaded successfully.")

#step2 Store the text and embeddings in a vectorstore
from langchain_community.vectorstores import FAISS
# FAISS.from_texts() embeds every string in `texts` and builds a
# searchable in-memory index in one call.
vectorstore= FAISS.from_texts(texts,embeddings)
print("Vectorstore created successfully.")

#step4 search by meaning


query= "What is a domestic animal?"
# Under the hood: embed the query -> compare it against every stored
# vector -> return the k closest matches by similarity (not keyword match!)
results = vectorstore.similarity_search(query, k=2) #k=2 means we want the top 2 results
print("Top matches for the query:")
for r  in results:
    print('-', r.page_content)


#step5 save and load the store
vectorstore.save_local("my_vectorestore")  # writes the FAISS index + metadata to disk

# NOTE: the correct kwarg is `allow_dangerous_deserialization`, not
# `allow_dangerous_code_execution` (typo below) - this raises a
# TypeError when you actually run this line. It's required because
# loading a FAISS index unpickles Python objects - only load files
# you created/trust.
vectorstore2= FAISS.load_local("my_vectorestore", embeddings,allow_dangerous_code_execution=True)

# NEXT STEP: In a real app we don't call similarity_search() directly -
# we wrap the vector store in a "retriever" so it can plug into a
# LangChain chain. See 5_retriever.py
