import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from pymongo import DeleteMany, MongoClient, UpdateOne
from pymongo.collection import Collection
from pymongo.database import Database


# ---------------------------------------------------------
# LOAD ENVIRONMENT VARIABLES
# ---------------------------------------------------------

load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env")

MONGODB_URI = os.getenv("MONGODB_URI")
DB_NAME = os.getenv("MONGODB_DB_NAME", "unibox_rag")
COLLECTION_NAME = os.getenv("MONGODB_COLLECTION_NAME", "documents")
VECTOR_INDEX_NAME = os.getenv("MONGODB_VECTOR_INDEX", "vector_index")


# ---------------------------------------------------------
# MONGODB CONNECTION
# ---------------------------------------------------------

if not MONGODB_URI:
    print("Warning: MONGODB_URI is not set in the .env file.")

client: Optional[MongoClient] = None
db: Optional[Database] = None
collection: Optional[Collection] = None


def get_db_client() -> MongoClient:
    """Return the MongoDB client instance."""

    global client

    if client is None:
        uri = os.getenv("MONGODB_URI")

        if not uri:
            raise ValueError(
                "MONGODB_URI is not set in environment or .env file."
            )

        client = MongoClient(
            uri,
            serverSelectionTimeoutMS=10000
        )

        # Test the connection
        client.admin.command("ping")

    return client


def get_collection(
    collection_name: str = COLLECTION_NAME
) -> Collection:
    """Return a collection from the database."""

    global db, collection

    if db is None:
        db_client = get_db_client()
        db = db_client[DB_NAME]

    if collection is None or collection.name != collection_name:
        collection = db[collection_name]

    return collection


# ---------------------------------------------------------
# INSERT / UPDATE DOCUMENTS
# ---------------------------------------------------------

def insert_documents(
    docs: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Insert or update documents in MongoDB.

    Each chunk is uniquely identified using:
        url + chunk_index
    """

    if not docs:
        return {
            "inserted": 0,
            "updated": 0
        }

    col = get_collection()

    operations = []
    max_chunk_by_url: Dict[str, int] = {}

    for doc in docs:

        if not doc.get("url"):
            continue

        if "chunk_index" not in doc:
            continue

        url = doc["url"]
        chunk_index = int(doc["chunk_index"])
        if url not in max_chunk_by_url or chunk_index > max_chunk_by_url[url]:
            max_chunk_by_url[url] = chunk_index

        update_fields: Dict[str, Any] = {
            "title": doc.get("title", ""),
            "text": doc.get("text", ""),
            "embedding": doc.get("embedding", []),
            "updated_at": datetime.now(timezone.utc),
        }
        if doc.get("source_type"):
            update_fields["source_type"] = doc["source_type"]

        operations.append(
            UpdateOne(
                {
                    "url": url,
                    "chunk_index": chunk_index
                },
                {
                    "$set": update_fields
                },
                upsert=True
            )
        )

    if not operations:
        return {
            "inserted": 0,
            "updated": 0
        }

    # Remove leftover ghost chunks when a re-crawled document shrinks.
    for url, max_idx in max_chunk_by_url.items():
        operations.append(
            DeleteMany(
                {
                    "url": url,
                    "chunk_index": {"$gte": max_idx + 1},
                }
            )
        )

    result = col.bulk_write(
        operations,
        ordered=False
    )

    return {
        "inserted": result.upserted_count,
        "updated": result.modified_count
    }


# ---------------------------------------------------------
# VECTOR SEARCH
# ---------------------------------------------------------

def vector_search(
    query_embedding: List[float],
    limit: int = 5,
    num_candidates: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Perform vector search using MongoDB Atlas Vector Search.

    Args:
        query_embedding: The query embedding vector.
        limit:           Maximum number of results to return.
        num_candidates:  Number of ANN candidates to consider.  When
                         ``None``, defaults to ``max(limit * 10, 50)``.
    """

    if not query_embedding:
        return []

    col = get_collection()

    # Allow a larger result set for downstream re-ranking.
    limit = max(1, min(limit, 50))

    # Number of candidates considered during vector search
    if num_candidates is None:
        num_candidates = max(limit * 10, 50)

    pipeline = [
        {
            "$vectorSearch": {
                "index": VECTOR_INDEX_NAME,
                "path": "embedding",
                "queryVector": query_embedding,
                "numCandidates": num_candidates,
                "limit": limit
            }
        },
        {
            "$project": {
                "_id": 0,
                "url": 1,
                "title": 1,
                "text": 1,
                "chunk_index": 1,
                "score": {
                    "$meta": "vectorSearchScore"
                }
            }
        }
    ]

    results = list(
        col.aggregate(pipeline)
    )

    return results


# ---------------------------------------------------------
# FEEDBACK
# ---------------------------------------------------------

def store_feedback(
    query: str,
    helpful: bool,
    result_urls: Optional[List[str]] = None
) -> str:
    """
    Store user feedback for a search result.
    """

    feedback_collection = get_collection("feedback")

    document = {
        "query": query,
        "helpful": helpful,
        "result_urls": result_urls or [],
        "created_at": datetime.now(timezone.utc)
    }

    result = feedback_collection.insert_one(document)

    return str(result.inserted_id)


# ---------------------------------------------------------
# DATABASE HEALTH CHECK
# ---------------------------------------------------------

def check_database_connection() -> bool:
    """Check whether MongoDB is reachable."""

    try:
        db_client = get_db_client()
        db_client.admin.command("ping")
        return True

    except Exception:
        return False