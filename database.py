
import os
import chromadb

from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")


CHROMA_PATH = Path(
    os.getenv(
        "CHROMA_PATH",
        str(BASE_DIR / "chroma_db")
    )
)

CHROMA_PATH.mkdir(
    parents=True,
    exist_ok=True
)


client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)


def create_collection(name):

    return client.get_or_create_collection(
        name=name,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        }
    )


def get_existing_collection(name):

    return client.get_collection(name=name)


def get_all_collections():

    return [
        collection.name
        for collection in client.list_collections()
    ]


def delete_collection(name):

    client.delete_collection(name=name)
