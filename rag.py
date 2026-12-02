from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

import numpy as np


EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 100
CHUNK_OVERLAP = 20
TOP_K = 3


class RAG:

    def __init__(self, knowledge_path):

        self.knowledge_path = Path(knowledge_path)

        # Load the embedding model
        self.model = SentenceTransformer(
            EMBEDDING_MODEL,
            device="cpu"
        )

        # Store (embedding, chunk_text) tuples
        self.document_store = []

        # Keep track of source filenames
        self.sources = []

        self.load_documents()

    def chunk_text(self, text):

        words = text.split()

        chunks = []

        step = CHUNK_SIZE - CHUNK_OVERLAP

        for start in range(0, len(words), step):

            chunk = words[start:start + CHUNK_SIZE]

            chunks.append(" ".join(chunk))

            if start + CHUNK_SIZE >= len(words):
                break

        return chunks

    def load_documents(self):

        # Accept a single text file or a directory
        if self.knowledge_path.is_file():

            if self.knowledge_path.suffix.lower() != ".txt":
                raise ValueError("Only .txt files are supported.")

            files = [self.knowledge_path]

        elif self.knowledge_path.is_dir():

            files = sorted(
                self.knowledge_path.rglob("*.txt")
            )

        else:
            raise FileNotFoundError(
                f"Knowledge path not found: {self.knowledge_path}"
            )

        all_chunks = []
        all_sources = []

        # Read and chunk each document
        for file in files:

            text = file.read_text(encoding="utf-8")

            chunks = self.chunk_text(text)

            for chunk in chunks:

                all_chunks.append(chunk)
                all_sources.append(file.name)

        if not all_chunks:
            raise ValueError("No knowledge content found.")

        # Generate embeddings in a batch
        embeddings = self.model.encode(
            all_chunks,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        # Store embeddings and original text
        self.document_store = list(
            zip(embeddings, all_chunks)
        )

        self.sources = all_sources

        print(f"Loaded {len(files)} knowledge documents.")
        print(f"Created {len(all_chunks)} knowledge chunks.")

    def retrieve(self, query, top_k=TOP_K):

        if top_k <= 0:
            return []

        # Generate embedding for the user prompt
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )

        # Extract stored embeddings
        stored_embeddings = np.array([
            embedding
            for embedding, text in self.document_store
        ])

        # Calculate cosine similarity
        similarities = cosine_similarity(
            query_embedding,
            stored_embeddings
        )[0]

        # Find the highest scoring chunks
        indices = np.argsort(
            similarities
        )[::-1][:top_k]

        results = []

        for index in indices:

            results.append({
                "text": self.document_store[index][1],
                "score": float(similarities[index]),
                "source": self.sources[index]
            })

        return results


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent

    rag = RAG(BASE_DIR / "knowledge")

    while True:

        query = input("\nSearch knowledge: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = rag.retrieve(query)

        for result in results:

            print(f"\nSource: {result['source']}")
            print(f"Similarity: {result['score']:.4f}")
            print(result["text"])
