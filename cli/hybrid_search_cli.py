import argparse
import logging
from dotenv import load_dotenv
from google import genai

from lib.hybrid_search import (
        normalize_scores,
        weighted_search_command,
        rrf_search_command,
)

from lib.search_utils import (
    DEFAULT_ALPHA,
    DEFAULT_SEARCH_LIMIT,
    RRF_K,
    LOG_FILE_PATH
)

from lib.evaluation import llm_judge_results

def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("normalize", help="Normalize a list of scores")
    normalize_parser.add_argument("scores", type=float, nargs="*", help="List of scores to normalize")

    weighted_search_parser = subparsers.add_parser("weighted-search", help="Perform a weighted search")
    weighted_search_parser.add_argument("query", type=str, help="Search query")
    weighted_search_parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Optional alpha parameter")
    weighted_search_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Number of results to return")

    rrf_search_parser = subparsers.add_parser("rrf-search", help="Perform a Reciprocal Rank Fusion(RRF) search")
    rrf_search_parser.add_argument("query", type=str, help="Search query")
    rrf_search_parser.add_argument("--k", type=int, default=RRF_K, help="RRF k parameter controlling weight distribution (default=60)")
    rrf_search_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch","cross_encoder"], help="Reranking method")
    rrf_search_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], help="Query enhancement method")
    rrf_search_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Number of results to return (default=5)")
    rrf_search_parser.add_argument("--evaluate", action="store_true", help="Use LLM to evaluate result relevance")
    
    args = parser.parse_args()

    match args.command:
        case "normalize":
            if len(args.scores) > 0:
                normalized_scores = normalize_scores(args.scores)
                for score in normalized_scores:
                    print(f"* {score:.4f}")
            
        case "weighted-search":
            result = weighted_search_command(args.query, args.alpha, args.limit)

            print(
                f"Weighted Hybrid Search Results for '{result['query']}' (alpha={result["alpha"]}):"
            )
            for i, res in enumerate(result["results"], 1):
                print(f"{i}. {res['title']}")
                print(f"   Hybrid Score: {res.get('score', 0):.3f}")
                metadata = res.get("metadata", {})
                if "bm_score" in metadata and "semantic_score" in metadata:
                    print(
                        f"   BM25: {metadata['bm25_score']:.3f}, Semantic: {metadata['semantic_score']:.3f}"
                    )
                print(f"   {res['document'][:100]}...")
                print()

        case "rrf-search":
            result = rrf_search_command(args.query, args.k, args.enhance, args.rerank_method, args.limit)

            if result["enhanced_query"]:
                print(
                    f"Enhanced query ({result['enhance_method']}): '{result['original_query']}' -> '{result['enhanced_query']}'\n"
                )

            if result["reranked"]:
                print(
                    f"Reranking top {len(result['results'])} results using {result['rerank_method']} method...)\n"
                )
            
            print(
                f"Reciprocal Rank Fusion Results for '{result['query']}' (k={result['k']}):"
            )

            for i, res in enumerate(result["results"], 1):
                print(f"{i}. {res['title']}")
                if "individual_score" in res:
                    print(f"   Rerank Score: {res.get('individual_score', 0):.3f}/10")
                if "batch_rank" in res:
                    print(f"   Rerank rank: {res.get('batch_rank', 0)}")
                if "crossencoder_score" in res:
                    print(f"   Cross Encoder Score: {res.get('crossencoder_score', 0):.3f}")
                print(f"   RRF Score: {res.get('score', 0)}")
                metadata = res.get("metadata", {})
                if "bm25_rank" in metadata and "semantic_rank" in metadata:
                    print(
                        f"   BM25 Rank: {metadata['bm25_rank']}, Semantic Rank: {metadata['semantic_rank']}"
                    )
                    print(f"   {res['document'][:100]}")
                    print()
            
            if args.evaluate:
                print("LLM Evaluation (0-3 relevance scale):")

                llm_scores = llm_judge_results(args.query, result["results"])

                for i, (res, score) in enumerate(zip(result["results"], llm_scores), start=1):
                    print(f"{i}. {res['titel']}: {score}/3")

        case _:
            parser.print_help()

if __name__ == "__main__":
    main()