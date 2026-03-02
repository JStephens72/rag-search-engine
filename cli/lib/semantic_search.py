from sentence_transformers import SentenceTransformer
import numpy as np
import os
import contextlib
import re
import json
from enum import Enum
from pathlib import Path

import time
from lib.search_utils import (
    CHUNK_EMBEDDINGS_PATH,
    CHUNK_METADATA_PATH,
    CACHE_DIR,
    DEFAULT_SEARCH_LIMIT,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_SEMANTIC_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DOCUMENT_PREVIEW_LENGTH,
    load_movies,
    format_search_result,
)

def quiet_model_load(model_name: str):
    with open(os.devnull, "w") as devnull, \
         contextlib.redirect_stdout(devnull), \
         contextlib.redirect_stderr(devnull):
        return SentenceTransformer(model_name)
    
class SemanticSearch:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2') -> None:
        self.model_name = model_name
        self.model = quiet_model_load(self.model_name)
        self.embeddings = None
        self.docments = None
        self.document_map = {}

        self.movie_embeddings_path = os.path.join(CACHE_DIR, "movie_embeddings.npy")

    def generate_embedding(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("string is empty")
        return self.model.encode([text])[0]
    
    def build_embeddings(self, documents: list[dict]):
        self.documents = documents
        self.document_map = {}
        movie_strings = []        
        for doc in self.documents:
            self.document_map[doc['id']] = doc
            movie_strings.append(f"{doc['title']}: {doc['description']}")
        self.embeddings = self.model.encode(movie_strings, show_progress_bar = True)

        os.makedirs(os.path.dirname(self.movie_embeddings_path), exist_ok=True)
        np.save(self.movie_embeddings_path, self.embeddings)        
        return self.embeddings
    
    def load_or_create_embeddings(self, documents):
        self.documents = documents
        self.document_map = {}
        for doc in self.documents:
            self.document_map[doc['id']] = doc

        if os.path.exists(self.movie_embeddings_path):
            self.embeddings = np.load(self.movie_embeddings_path)
            if len(self.embeddings) == len(documents):
                return self.embeddings

        return self.build_embeddings(documents)
    
    def search(self, query, limit):
        if self.embeddings is None or self.embeddings.size == 0:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")
        query_embedding = self.generate_embedding(query)
        similarity_scores = []
        for embedding, doc in zip(self.embeddings, self.documents):
            similarity_scores.append((cosine_similarity(query_embedding, embedding), doc))
        sorted_items = sorted(similarity_scores, key=lambda x: x[0], reverse=True)
        results = []
        for item in sorted_items[:limit]:
            results.append({
                "score": item[0],
                "title": item[1]['title'],
                "description": item[1]['description']
            })
        return results
    
class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None
        
    def build_chunk_embeddings(self, documents):
        self.documents = documents
        self.document_map = {}
        for doc in self.documents:
            self.document_map[doc['id']] = doc

        all_chunks = []
        chunk_metadata = []

        for idx, doc in enumerate(self.documents):
            text = doc.get("description", "")
            if not text.strip():
                continue

            chunks = semantic_chunk(
                text, 
                max_chunk_size=DEFAULT_SEMANTIC_CHUNK_SIZE,
                overlap=DEFAULT_CHUNK_OVERLAP)
            
            for i, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                chunk_metadata.append({
                    "movie_idx": idx,
                    "chunk_idx": i,
                    "total_chunks": len(chunks),
                })

        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar = True)
        self.chunk_metadata = chunk_metadata

        os.makedirs(os.path.dirname(CHUNK_EMBEDDINGS_PATH), exist_ok=True)
        np.save(CHUNK_EMBEDDINGS_PATH, self.chunk_embeddings)
        with open(CHUNK_METADATA_PATH, "w") as f:
            json.dump({
                "chunks": chunk_metadata,
                "total_chunks": len(all_chunks),
            }, f, indent=2)

        return self.chunk_embeddings
    
    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {}
        for doc in self.documents:
            self.document_map[doc['id']] = doc

        if os.path.exists(CHUNK_EMBEDDINGS_PATH) and os.path.exists(CHUNK_METADATA_PATH):
            self.chunk_embeddings = np.load(CHUNK_EMBEDDINGS_PATH)
            with open(CHUNK_METADATA_PATH, "r") as f:
                data = json.load(f)
                self.chunk_metadata = data["chunks"]
            return self.chunk_embeddings
        
        return self.build_chunk_embeddings(documents)
    
    def search_chunks(self, query: str, limit: int = 10):
        if self.chunk_embeddings is None or self.chunk_metadata is None:
            raise ValueError("No embeddings loaded. Call `load_or_create_chunk_embeddings` first.")
        
        query_embedding = self.generate_embedding(query)
        
        chunk_scores = []
        for i, chunk_embedding in enumerate(self.chunk_embeddings):
            similarity = cosine_similarity(query_embedding, chunk_embedding)
            chunk_scores.append({
                "chunk_idx": i,
                "movie_idx": self.chunk_metadata[i]["movie_idx"],
                "score": similarity,
            })
        
        movie_scores = {}
        for chunk_score in chunk_scores:
            movie_idx = chunk_score["movie_idx"]
            if (
                movie_idx not in movie_scores
                or chunk_score["score"] > movie_scores[movie_idx]
            ):
                movie_scores[movie_idx] = chunk_score["score"]
        
        sorted_movies = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)

        results = []
        for movie_idx, score in sorted_movies[:limit]:
            if movie_idx is None:
                continue
            doc = self.documents[movie_idx]
            results.append(
                format_search_result(
                    doc_id=doc["id"],
                    title=doc["title"],
                    document=doc["description"][:DOCUMENT_PREVIEW_LENGTH],
                    score=score,
                )
            )

        return results

def verify_model() -> None:
    search_instance = SemanticSearch()
    print(f"Model loaded: {search_instance.model}")
    print(f"Max sequence length: {search_instance.model.max_seq_length}")

def embed_text(text: str):
    search_instance = SemanticSearch()
    embedding = search_instance.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def verify_embeddings():
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"   # or "critical"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    search_instance = SemanticSearch()
    movies = load_movies()
    embeddings = search_instance.load_or_create_embeddings(movies)

    print(f"Number of docs:   {len(movies)}")
    print(f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")

def embed_query_text(query: str) -> list[float]:
    search_instance = SemanticSearch()
    embedding = search_instance.generate_embedding(query)

    print(f"Query: {query}")
    print(f"First 5 dimensions: {embedding[:5]}")
    print(f"Shape: {embedding.shape}")

def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)

def semantic_search(query, limit = DEFAULT_SEARCH_LIMIT):
    search_instance = SemanticSearch()
    documents = load_movies()
    search_instance.load_or_create_embeddings(documents)

    results = search_instance.search(query, limit)

    print(f"Query: {query}")
    print(f"Top {len(results)} results:")
    print()

    for i, result in enumerate(results, 1):
        print(f"{i}. {result['title']} (score: {result['score']:.4f}")
        print(f"   {result['description'][:100]}")
        print()

def fixed_size_chunking(
        text: str, 
        chunk_size: int = DEFAULT_CHUNK_SIZE, 
        overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> list[str]:
    words = text.split()
    chunks = []

    n_words = len(words)
    i=0
    while i < n_words:
        chunk_words = words[i : i + chunk_size]
        if chunks and len(chunk_words) <= overlap:
            break

        chunks.append(" ".join(chunk_words))
        i += chunk_size - overlap

    return chunks

def chunk_text(
        text: str,
        chunk_size: int = DEFAULT_CHUNK_SIZE, 
        overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
    chunks = fixed_size_chunking(text, chunk_size, overlap)
    print(f"Chunking {len(text)} characters")
    for i, chunk in enumerate(chunks):
        print(f"{i+1}. {chunk}")

def semantic_chunk(
        text: str, 
        max_chunk_size: int = DEFAULT_SEMANTIC_CHUNK_SIZE, 
        overlap: int = DEFAULT_CHUNK_OVERLAP
    ) -> list[str]:
        text = text.strip()
        
        if not text:
            return []
        sentences = re.split(r"(?<=[.!?])\s+", text)
        if (
            len(sentences) == 1 
            and not text.endswith(('.', '?', '!'))
        ):
            sentences = [text]
        
        chunks = []
        i = 0
        n_sentences = len(sentences)

        while i < n_sentences:
            chunk_sentences = sentences[i : i + max_chunk_size]
            if chunks and len(chunk_sentences) <= overlap:
                break

            cleaned_sentences = []
            for chunk_sentence in chunk_sentences:
                cleaned_sentences.append(chunk_sentence.strip())
            if not cleaned_sentences:
                continue
            chunk = " ".join(cleaned_sentences)
            chunks.append(chunk)
            i += max_chunk_size - overlap
        return chunks

def semantic_chunk_text(
        text: str,
        max_chunk_size: int = DEFAULT_SEMANTIC_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> None:
    chunks = semantic_chunk(text, max_chunk_size, overlap)
    print(f"Semantically chunking {len(text)} characters")
    for i, chunk in enumerate(chunks):
        print(f"{i + 1}. {chunk}")

def embed_chunks_command() -> np.ndarray:
    documents = load_movies()
    searcher = ChunkedSemanticSearch()    
    return searcher.load_or_create_chunk_embeddings(documents)

def search_chunked_command(query: str, limit: int):
    documents = load_movies()
    searcher = ChunkedSemanticSearch()    
    searcher.load_or_create_chunk_embeddings(documents)
    results = searcher.search_chunks(query, limit)
    return {"query": query, "results": results}