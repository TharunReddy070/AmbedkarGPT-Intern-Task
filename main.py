import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


# Load the speech file
def load_text_file(path="speech.txt"):
    loader = TextLoader(path)
    return loader.load()


# Split text into smaller chunks
def split_into_chunks(docs):
    splitter = CharacterTextSplitter(
        chunk_size=250,
        chunk_overlap=40,
        separator=""
    )
    chunks = splitter.split_documents(docs)
    print(f"Chunks created: {len(chunks)}")
    return chunks


# Build Chroma vector database
def create_vectorstore(chunks):
    embed_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectordb = Chroma.from_documents(
        chunks,
        embed_model,
        persist_directory="./chroma_db"
    )
    return vectordb


# Create RetrievalQA chain
def build_qa_chain(vectordb):
    llm = Ollama(
        model="mistral",
        temperature=0.1,
        verbose=False
    )

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
Answer only using the context below.
If the answer is not in the context, say:
"I cannot answer based on the provided speech."

Context:
{context}

Question:
{question}

Answer:
"""
    )

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectordb.as_retriever(search_kwargs={"k": 1}),
        return_source_documents=False,
        chain_type_kwargs={"prompt": prompt}
    )
    return qa


# Interactive question answering loop
def interactive_loop(qa):
    print("Ask questions about the speech (type 'exit' to quit).")

    while True:
        query = input("Question: ")
        if query.lower() == "exit":
            break

        result = qa.invoke({"query": query})
        print("\nAnswer:", result["result"], "\n")


# Main pipeline function
def run_pipeline():
    docs = load_text_file()
    chunks = split_into_chunks(docs)
    vectordb = create_vectorstore(chunks)
    qa_chain = build_qa_chain(vectordb)
    interactive_loop(qa_chain)


# Entry point
if __name__ == "__main__":
    run_pipeline()
