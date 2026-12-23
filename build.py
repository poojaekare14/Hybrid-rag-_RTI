import re
from pathlib import Path
from uuid import uuid4

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    SparseVectorParams,
    Distance,
    Modifier,
)


# Project configuration
BASE_DIR = Path(__file__).parent
DATA_FOLDER = BASE_DIR / "data"
DB_PATH = str(BASE_DIR / "RTI_qdrant_hybrid")
COLLECTION_NAME = "rti_act_hybrid"

DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SPARSE_MODEL = "Qdrant/bm25"


def build_hybrid_knowledge_base():
    # 1. Find PDF files
    pdf_files = list(DATA_FOLDER.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in: {DATA_FOLDER}"
        )

    print("PDF files found:", len(pdf_files))

    # 2. Extract text from all PDF pages
    documents = []

    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))

        print(f"Processing: {pdf_path.name}")
        print("Total pages:", len(reader.pages))

        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""

            doc = Document(
                page_content=page_text,
                metadata={
                    "source_file": pdf_path.name,
                    "page": page_num,
                },
            )
            documents.append(doc)

    print("Total page documents:", len(documents))

    # 3. Clean extracted text
    for doc in documents:
        text = doc.page_content
        text = re.sub(r"(?m)^\s*\d+\s*$", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        doc.page_content = text.strip()

    # 4. Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks were created from the PDFs.")

    print("Total chunks created:", len(chunks))

    # 5. Load dense and sparse embedding models
    embeddings = HuggingFaceEmbeddings(
        model_name=DENSE_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    sparse_embeddings = FastEmbedSparse(
        model_name=SPARSE_MODEL
    )

    # 6. Connect to local Qdrant
    client = QdrantClient(path=DB_PATH)

    try:
        # Do not delete or overwrite an existing collection silently.
        if client.collection_exists(COLLECTION_NAME):
            raise RuntimeError(
                f"Collection '{COLLECTION_NAME}' already exists. "
                "It was not overwritten. If you intentionally want to "
                "rebuild it, delete the existing collection/database first."
            )

        # 7. Create a collection with dense and sparse vector configurations
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": VectorParams(
                    size=384,
                    distance=Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(
                    modifier=Modifier.IDF
                )
            },
        )

        # 8. Initialize Qdrant vector store in Hybrid mode
        qdrant_hybrid = QdrantVectorStore(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding=embeddings,
            sparse_embedding=sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
            vector_name="dense",
            sparse_vector_name="sparse",
        )

        # 9. Generate unique IDs and store chunks
        ids = [str(uuid4()) for _ in range(len(chunks))]

        qdrant_hybrid.add_documents(
            documents=chunks,
            ids=ids,
        )

        collection_info = client.get_collection(COLLECTION_NAME)

        print("Hybrid indexing completed!")
        print("Total chunks stored:", collection_info.points_count)

    finally:
        client.close()


if __name__ == "__main__":
    build_hybrid_knowledge_base()
