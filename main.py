from fastapi import UploadFile, File, HTTPException
from database import  get_existing_collection,get_all_collections, delete_collection, create_collection
from schemas import QueryRequest
from rag_pipeline import agentic_rag
import re
from pathlib import Path

from fastapi import FastAPI, UploadFile, File
from database import get_existing_collection

from data_loader import read_uploaded_file, store_documents
from pprint import pprint
import logging

from fastapi import Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse

from api import router as medical_api_router
from fastapi import Depends
from auth import verify_api_key


logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent


app = FastAPI(
    title="Agentic Medical AI Assistant",
    description=(
        "An intelligent medical information system "
        "powered by Agentic RAG and LangGraph."
    ),
    version="1.0.0",
    dependencies=[Depends(verify_api_key)]
)



app.include_router(medical_api_router)


# Static files
# app.mount(
#     "/static",
#     StaticFiles(directory=str(BASE_DIR / "static")),
#     name="static"
# )

# # Templates
# templates = Jinja2Templates(
#     directory=str(BASE_DIR / "templates")
# )


# # Frontend homepage
# @app.get("/", response_class=HTMLResponse)
# def home(request: Request):

#     return templates.TemplateResponse(
#         request=request,
#         name="index.html",
#         context={}
#     )


@app.post("/upload-dataset",
          include_in_schema=False,
        dependencies=[Depends(verify_api_key)])
def upload_dataset(file: UploadFile = File(...)):

    df = read_uploaded_file(file)

    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="The uploaded dataset is empty"
        )

    # Generate collection name from filename
    collection_name = Path(file.filename or "").stem.lower()

    # Replace spaces and special characters
    collection_name = re.sub(
        r"[^a-z0-9_-]", "_", collection_name
    ).strip("_-")

    if not 3 <= len(collection_name) <= 63:
        raise HTTPException(
            status_code=400,
            detail="Collection name must contain 3 to 63 characters"
        )
    # Check for duplicate filename
    if collection_name in get_all_collections():
        raise HTTPException(
            status_code=409,
            detail=f"Dataset '{file.filename}' already exists. Duplicate upload is not allowed."
        )

    # Read dataset
    df = read_uploaded_file(file)

    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="Dataset is empty"
        )
    
    # Create or retrieve collection
   
    collection = create_collection(collection_name)

    # Store documents in ChromaDB
    total = store_documents(
        df,
        collection,
        file.filename
    )

    return {
        "message": "Dataset uploaded successfully",
        "filename": file.filename,
        "collection": collection_name,
        "documents_added": total,
        "total_documents": collection.count()
    }

# @app.get("/collections")
# def list_collections():

#     return {
#         "collections": get_all_collections()
#     }

@app.get("/collections",
         include_in_schema=False,
         dependencies=[Depends(verify_api_key)])
def list_collections():

    collections = get_all_collections()

    return {
        "total_collections": len(collections),
        "collections": [
            {
                "name": name,
                "total_documents": get_existing_collection(name).count()
            }
            for name in collections
        ]
    }
#End point for ask


@app.post("/ask",
          include_in_schema=False,
          dependencies=[Depends(verify_api_key)])
def ask_question(request: QueryRequest):

    input_state = {
        "query": request.query,

        "history": [
            message.model_dump()
            for message in request.history
        ],

        "iteration_count": 0,

        "visited_sources": []
    }

    executed_nodes = []

    final_state = {}

    try:

        for step in agentic_rag.stream(
            input_state,
            stream_mode="updates",
            config={"recursion_limit": 30}
        ):

            for key, value in step.items():

                if isinstance(value, dict):

                    final_state.update(value)

                if key == "Rewrite_Query":

                    print("Finished running Rewrite_Query")

                elif key == "Retrieve_Documents":

                    print(
                        f"Finished running {key} from "
                        f"{final_state.get('source')}"
                    )

                elif key == "Relevance_Checker":

                    print(
                        f"Finished running {key} coming from "
                        f"{final_state.get('source')}"
                    )

                else:

                    print(f"Finished running {key}:")

                executed_nodes.append(key)

        return {
            "query": request.query,

            "standalone_query": final_state.get(
                "standalone_query",
                request.query
            ),

            "response": final_state.get("response"),

            "source": final_state.get("source"),

            "executed_nodes": executed_nodes,

            "iteration_count": final_state.get(
                "iteration_count", 0
            ),

            "visited_sources": final_state.get(
                "visited_sources", []
            ),

            "references": final_state.get(
                "references", []
            )
        }

    except Exception:

        logger.exception("Question processing failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to process question"
        )
    
#Delete module
@app.delete("/delete-collection/{collection_name}",
            include_in_schema=False,
            dependencies=[Depends(verify_api_key)])
def remove_collection(collection_name: str):

    if collection_name not in get_all_collections():

        raise HTTPException(
            status_code=404,
            detail=f"Collection '{collection_name}' does not exist"
        )

    delete_collection(collection_name)

    return {
        "message": "Collection deleted successfully",
        "deleted_collection": collection_name,
        "remaining_collections": get_all_collections()
    }