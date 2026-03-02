import argparse
from lib.search_utils import (
    DEFAULT_SEARCH_LIMIT,
    RRF_K,
)

from lib.augmented_generation import (
    rag_command,
    summarize_command,
    citations_command,
    question_command,
)


def main():
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for answer generation")

    summarize_parser = subparsers.add_parser(
        "summarize", help="Generate a summary of the search results."
    )
    summarize_parser.add_argument("query", type=str, help="Search query for summarization")
    summarize_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Maximum number of documents to summarize")

    citations_parser = subparsers.add_parser(
        "citations", help="Generate answer with citations"
    )
    citations_parser.add_argument("query", type=str, help="Search query for answer generation")
    citations_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Maximum number of documents to use")

    questions_parser = subparsers.add_parser(
        "question", help="Generate answer to a question"
    )
    questions_parser.add_argument("query", type=str, help="Search query for answer generation")
    questions_parser.add_argument("--limit", type=int, default=DEFAULT_SEARCH_LIMIT, help="Maximum number of documents to use")

    args = parser.parse_args()

    match args.command:
        case "rag":
            result = rag_command(args.query)

            print("Search Results:")
            for document in result["search_results"]:
                print(f"  - {document['title']}")
            print()
            print("RAG Response:")
            print(f"{result['answer']}")

        case "summarize":
            result = summarize_command(args.query, args.limit)

            print("Search Results:")
            for document in result["search_results"]:
                print(f"  - {document['title']}")
            print()
            print("LLM Summary:")
            print(f"{result['summary']}")

        case "citations":
            result = citations_command(args.query, args.limit)
            
            print("Search Results:")
            for document in result["search_results"]:
                print(f"  - {document['title']}")
            print()
            print("LLM Answer:")
            print(f"{result['answer']}")

        case "question":
            result = question_command(args.query, args.limit)

            print("Search Results:")
            for document in result["search_results"]:
                print(f"  - {document['title']}")
            print()
            print("Answer:")
            print(f"{result['answer']}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()