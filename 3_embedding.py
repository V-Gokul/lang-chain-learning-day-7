# ============================================================
# LESSON 3: EMBEDDINGS
# ============================================================
# SCENARIO:
#   Computers can't compare "meaning" of text directly, but they CAN
#   compare vectors of numbers using math (e.g. cosine similarity).
#   An embedding model converts text into a fixed-length vector such
#   that texts with similar MEANING end up as vectors that are close
#   together in that vector space (even if the wording is different).
#
#   Example: "capital of France" and "Paris is the capital" would
#   produce vectors that are close together, while "capital of
#   France" and "recipe for pasta" would be far apart.
#
#   Pipeline so far: 1. Load -> 2. Split -> [3. Embed] -> 4. Store -> ...
#
# WHAT THIS FILE DEMONSTRATES:
#   - embed_query(): embed a single piece of text (e.g. a user question)
#   - embed_documents(): embed a batch of texts (e.g. our chunks)

from langchain_huggingface import HuggingFaceEmbeddings


#small free embedding model
# all-MiniLM-L6-v2 runs locally (downloaded from HuggingFace Hub, cached
# after first run) - no API key or internet cost needed after download.
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

text= "what is the capital of France?"
vector = embeddings.embed_query(text)  # -> single embedding vector (list[float])
print("vector length",len(vector))     # e.g. 384 dimensions for this model
print(vector[:10])                     # just peek at the first 10 numbers

texts = [
    "LangChain is an LLM framework.",
    "Python is a programming language.",
    "Embeddings convert text into vectors."
]

vectors = embeddings.embed_documents(texts)  # -> one embedding vector per input text
print("Number of vectors:", len(vectors))
print("Embedding size:", len(vectors[0]))
print("First vector (first 10 values):")
print(vectors[0][:10])

# NEXT STEP: Embedding text on the fly for every search would be slow.
# Instead we pre-compute embeddings for all our chunks once and store
# them in a searchable index called a vector store. See 4_vectorstore.py
