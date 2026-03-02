import os

from dotenv import load_dotenv
from google import genai

from .hybrid_search import HybridSearch
from .search_utils import (
    DEFAULT_SEARCH_LIMIT,
    RRF_K,
    SEARCH_MULTIPLIER,
    load_movies,
)

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)
model = "gemini-2.5-flash"

def generate_answer(search_results: list[dict], query: str, limit: int=DEFAULT_SEARCH_LIMIT) -> str:
    context=""

    for result in search_results[:limit]:
        context += f"{result['title']}: {result['document']}\n\n"

    prompt = f"""Hoopla is a streaming service for movies. You are a RAG agent that provides a human answer
to the user's query based on the documents that were retrieved during search. Provide a comprehensive
answer that addresses the user's query.
a

Query: {query}

Documents:
{context}
"""
    
    response = client.models.generate_content(model=model, contents=prompt)    
    return (response.text or "").strip()

def generate_summary(search_results: list[dict], query: str, limit: int=DEFAULT_SEARCH_LIMIT) -> str:
    context = ""

    for result in search_results[:limit]:
        context += f"{result['title']}: {result['document']}\n\n"

    prompt = f"""
Provide information useful to this query by synthesizing information from multiple search results in detail.
The goal is to provide comprehensive information so that users know what their options are.
Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.
This should be tailored to Hoopla users. Hoopla is a movie streaming service.
Query: {query}
Search Results:
{context}
Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:
"""
    response = client.models.generate_content(model=model, contents=prompt)
    return (response.text or "").strip()

def generate_answer_with_citations(search_results: list[dict], query: str, limit: int=DEFAULT_SEARCH_LIMIT) -> str:
    context = ""

    for i, result in enumerate(search_results[:limit], start=1):
        context += f"[{i}]: {result['title']}; {result['document']}\n\n"

    prompt = f"""Answer the question or provide information based on the provided documents.

This should be tailored to Hoopla users. Hoopla is a movie streaming service.

If not enough information is available to give a good answer, say so but give as good of an answer as you can while citing the sources you have.

Query: {query}

Documents:
{context}

Instructions:
- Provide a comprehensive answer that addresses the query
- Cite sources using [1], [2], etc. format when referencing information
- If sources disagree, mention the different viewpoints
- If the answer isn't in the documents, say "I don't have enough information"
- Be direct and informative

Answer:"""
        
    response = client.models.generate_content(model=model, contents=prompt)
    return (response.text or "").strip()

def generate_answer_to_question(search_results: list[dict], query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> str:
    context = ""

    for result in search_results:
        context += f"{result['title']}: {result['document']}\n\n"

    prompt = f"""Answer the user's question based on the provided movies that are available on Hoopla.

This should be tailored to Hoopla users. Hoopla is a movie streaming service.

Question: {query}

Documents:
{context}

Instructions:
- Answer questions directly and concisely
- Be casual and conversational
- Don't be cringe or hype-y
- Talk like a normal person would in a chat conversation

Answer:"""
    
    response = client.models.generate_content(model=model, contents=prompt)
    return (response.text or "").strip()

    

def rag(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> dict:
    movies = load_movies()
    hybrid_search = HybridSearch(movies)

    search_results = hybrid_search.rrf_search(query, k=RRF_K, limit=limit * SEARCH_MULTIPLIER)

    if not search_results:
        return {
            "query": query,
            "search_results": [],
            "error": "No results found",
        }
    
    answer = generate_answer(search_results, query, limit)

    return {
        "query": query,
        "search_results": search_results[:limit],
        "answer": answer,
    }

def summarize(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> dict:
    movies = load_movies()
    hybrid_search = HybridSearch(movies)

    search_results = hybrid_search.rrf_search(query, k=RRF_K, limit=limit * SEARCH_MULTIPLIER)

    if not search_results:
        return {
            "query": query,
            "search_results": [],
            "error": "No results found",
        }
    
    summary = generate_summary(search_results, query, limit)

    return {
        "query": query,
        "search_results": search_results[:limit],
        "summary": summary,
    }


def rag_command(query: str) -> dict:
    return rag(query)

def summarize_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> dict:
    return summarize(query, limit)

def citations_command(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> dict:
    movies = load_movies()
    hybrid_search = HybridSearch(movies)

    search_results = hybrid_search.rrf_search(query, k=RRF_K, limit = limit * SEARCH_MULTIPLIER)

    if not search_results:
        return {
            "query": query,
            "error": "No results found",
        }
    
    answer = generate_answer_with_citations(search_results, query, limit)

    return {
        "query": query,
        "search_results": search_results[:limit],
        "answer": answer,
    }

def question_command(query: str, limit: int=DEFAULT_SEARCH_LIMIT) -> dict:
    movies = load_movies()
    hybrid_search = HybridSearch(movies)

    search_results = hybrid_search.rrf_search(query, k=RRF_K, limit = limit * SEARCH_MULTIPLIER)

    if not search_results:
        return {
            "query": query,
            "error": "No results found"
        }
    
    answer = generate_answer_to_question(search_results, query, limit)

    return {
        "query": query,
        "search_results": search_results[:limit],
        "answer": answer,
    }