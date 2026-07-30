# ============================================================
# LESSON 2: TEXT SPLITTING (a.k.a. "Chunking")
# ============================================================
# SCENARIO:
#   LLMs and embedding models have limited context windows, and
#   retrieval works better on small, focused chunks of text rather
#   than one giant document. A text splitter breaks long text into
#   smaller overlapping "chunks" so that:
#     - each chunk fits comfortably in an embedding model's input
#     - each chunk is small/specific enough to be a precise search
#       result (instead of returning an entire book for one question)
#     - overlap between chunks avoids cutting a sentence/idea in half
#
#   Pipeline so far: 1. Load -> [2. Split] -> 3. Embed -> 4. Store -> ...
#
# WHAT THIS FILE DEMONSTRATES:
#   - Splitting a raw string with RecursiveCharacterTextSplitter
#   - Splitting loaded Document objects (keeps metadata attached to
#     each chunk, unlike splitting raw strings)

long_text ="Langchai is a popular Thai dessert made from mung beans, coconut milk, and sugar. It is often served with ice and can be found in many street food stalls across Thailand. The dessert has a unique texture and flavor that is both sweet and refreshing, making it a favorite among locals and tourists alike."

print('long_text length', len(long_text))


from langchain_text_splitters import RecursiveCharacterTextSplitter

# RecursiveCharacterTextSplitter tries to split on paragraph/sentence/word
# boundaries first (recursively), only falling back to a hard character
# cut if a chunk still doesn't fit within chunk_size.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=80, #each chunk will have 80 characters
    chunk_overlap=10 # 10 characters will overlap between chunks
)
chunks= splitter.split_text(long_text)  # split_text() works on a plain string, returns list[str]

# print("Number of chunks ", len(chunks))
# for i, chunk in enumerate(chunks):
#     print(f"Chunk{  i+1}: {chunk}")



    #Splitting Documents (from loader)

from langchain_community.document_loaders import TextLoader

documents= TextLoader('./sample.txt').load()
# split_documents() works on Document objects (from loaders) and preserves
# each chunk's metadata (e.g. source file), returning list[Document]
chunks= splitter.split_documents(documents)
print("Number of document chunks ", len(chunks))
for i, chunk in enumerate(chunks):
        print(f"\n Document Chunk{  i+1}: {chunk}")

# NEXT STEP: Each chunk still needs to become a numeric vector so a
# computer can compare "meaning" between chunks and a query.
# See 3_embedding.py
