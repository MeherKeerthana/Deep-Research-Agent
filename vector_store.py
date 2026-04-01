from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def build_vector_store(paragraphs):

    db = FAISS.from_texts(paragraphs, embedding_model)

    return db


def retrieve_context(db, query, k=20):

    docs = db.similarity_search(query, k=k)

    return [doc.page_content for doc in docs]