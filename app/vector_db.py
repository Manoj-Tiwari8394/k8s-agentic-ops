import os
from sentence_transformers import SentenceTransformer
import faiss

class LocalVectorDB:
    def __init__(self, doc_path: str):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = None
        self.chunks = []
        self._initialize_db(doc_path)

    def _initialize_db(self, doc_path: str):
        if not os.path.exists(doc_path):
            self.chunks = ["Default policy: Keep cluster nodes patched and secure."]
        else:
            with open(doc_path, "r") as f:
                content = f.read()
            # Split document by lines/sentences
            self.chunks = [line.strip() for line in content.split("\n") if line.strip()]

        # Generate structural embeddings
        embeddings = self.model.encode(self.chunks)
        dimension = embeddings.shape[1]
        
        # Build the physical FAISS index
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)

    def retrieve_context(self, query: str, top_k: int = 1) -> str:
        query_embedding = self.model.encode([query])
        distances, indices = self.index.search(query_embedding, top_k)
        
        retrieved_chunks = [self.chunks[idx] for idx in indices[0] if idx != -1]
        return " ".join(retrieved_chunks)
