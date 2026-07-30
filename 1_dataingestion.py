# ============================================================
# LESSON 1: DATA INGESTION (a.k.a. "Document Loading")
# ============================================================
# SCENARIO:
#   Before an LLM can answer questions about YOUR data (a RAG app),
#   you first need to pull that data into Python as LangChain
#   "Document" objects. Document loaders read files from disk (or
#   the web, databases, etc.) and wrap each piece of content into a
#   Document(page_content=..., metadata=...) object.
#
#   This is step 1 of the RAG pipeline:
#   [1. Load] -> 2. Split -> 3. Embed -> 4. Store -> 5. Retrieve -> 6. Chain (ask LLM)
#
# WHAT THIS FILE DEMONSTRATES:
#   - Loading a plain .txt file with TextLoader
#   - Loading a multi-page .pdf file with PyPDFLoader (1 Document per page)

#create a sample file to load
# text ="Langchai is a popular Thai dessert made from mung beans, coconut milk, and sugar. It is often served with ice and can be found in many street food stalls across Thailand. The dessert has a unique texture and flavor that is both sweet and refreshing, making it a favorite among locals and tourists alike."

# with open("sample.txt","w") as f:
#     f.write(text)

# print("Sample file created successfully.")


# --- Loading a plain text file ---------------------------------
from langchain_community.document_loaders import TextLoader

loader = TextLoader('./sample.txt')
documents = loader.load()  # returns a list of Document objects (1 doc per file, here)

print("Number of documents loaded",len(documents))
print("content:")
print(documents[0].page_content)  # the raw text content of the file, stored as a Document




# --- Loading a PDF file (1 Document per page) -------------------
from langchain_community.document_loaders import PyPDFLoader
loader= PyPDFLoader('./RTCFR_Framework_for_Better_Prompting.pdf')
pages = loader.load()  # PyPDFLoader splits a PDF into one Document per page automatically
print('Number of pages loaded:',len(pages))
print('content of first page:')
print(pages[0].page_content)

# NEXT STEP: These loaded documents are often too long to feed directly
# to an LLM or embedding model, so lesson 2 splits them into smaller
# chunks. See 2_textspitter.py
