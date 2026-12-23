import os
from pathlib import Path

import streamlit as st
from qdrant_client import QdrantClient

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough


# Project configuration
BASE_DIR = Path(__file__).parent
DB_PATH = str(BASE_DIR / "RTI_qdrant_hybrid")
COLLECTION_NAME = "rti_act_hybrid"

DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SPARSE_MODEL = "Qdrant/bm25"


@st.cache_resource
def get_hybrid_rag_chain():
    # 1. Configure Gemini API key
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]

    # 2. Load the same dense and sparse models used during indexing
    embeddings = HuggingFaceEmbeddings(
        model_name=DENSE_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    sparse_embeddings = FastEmbedSparse(
        model_name=SPARSE_MODEL
    )

    # 3. Connect to the existing local Qdrant database
    client = QdrantClient(path=DB_PATH)

    # 4. Check that the Hybrid collection exists
    if not client.collection_exists(COLLECTION_NAME):
        client.close()
        raise RuntimeError(
            "Hybrid knowledge base not found. Run build.py first."
        )

    # 5. Connect LangChain to the existing Hybrid collection
    qdrant_hybrid = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name="dense",
        sparse_vector_name="sparse",
    )

    # 6. Create Hybrid retriever
    hybrid_retriever = qdrant_hybrid.as_retriever(
        search_kwargs={"k": 5}
    )

    # 7. Initialize Gemini
    llm = init_chat_model(
        "google_genai:gemini-3.5-flash-lite"
    )

    # 8. Grounded prompt, based on the notebook
    prompt_template = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an RTI Citizen Assistance chatbot for the Indian
            Right to Information (RTI) Act, 2005 and RTI Rules, 2012.

            Answer the user's question strictly using ONLY the provided context.
            Cite relevant Section or Rule numbers when mentioned in the context.
            Mention the source filename and page number when available.

            If the answer is not present in the context, say:
            "I couldn't find this information in the provided RTI documents."

            Do not use outside knowledge or invent legal information.
            Respond clearly and concisely.
            This chatbot provides educational information, not legal advice.
            """
        ),
        (
            "human",
            """
            Use the following retrieved context to answer the question.

            Context:
            {context}

            Question:
            {question}
            """
        ),
    ])

    # 9. Format retrieved chunks with source and page metadata
    def format_docs(docs):
        formatted = []

        for doc in docs:
            source = doc.metadata.get("source_file", "Unknown")
            page = doc.metadata.get("page", "Unknown")

            formatted.append(
                f"[Source: {source} | Page: {page}]\n"
                f"{doc.page_content}"
            )

        return "\n\n---\n\n".join(formatted)

    # 10. Create the end-to-end Hybrid RAG chain
    hybrid_rag_chain = (
        RunnableParallel({
            "context": hybrid_retriever | format_docs,
            "question": RunnablePassthrough(),
        })
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return hybrid_rag_chain
