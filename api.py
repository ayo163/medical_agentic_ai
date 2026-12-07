
import logging

from fastapi import APIRouter, Depends, HTTPException

from rag_pipeline import agentic_rag

from schemas import QueryRequest, MedicalAPIResponse

from auth import verify_api_key


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api/v1",
    tags=["Medical AI API"]
)


@router.post(
    "/ask",
    response_model=MedicalAPIResponse,
    dependencies=[Depends(verify_api_key)]
)
def ask_medical_question(request: QueryRequest):

    try:

        # Prepare LangGraph input
        input_state = {

            "query": request.query,

            "history": [
                message.model_dump()
                for message in request.history
            ],

            "iteration_count": 0,

            "visited_sources": [],

            "references": []
        }

        # Execute the Agentic RAG workflow
        result = agentic_rag.invoke(
            input_state,
            config={
                "recursion_limit": 30
            }
        )

        # Get the generated response
        response = result.get("response")

        # Support both plain text and structured responses
        if isinstance(response, dict):

            answer = response.get("answer", "")

        else:

            answer = response

        if not isinstance(answer, str) or not answer.strip():

            raise HTTPException(
                status_code=502,
                detail="No valid answer was generated"
            )

        # Construct JSON response
        return MedicalAPIResponse(

            status=(
                "success"
                if result.get("is_relevant") == "yes"
                else "insufficient_evidence"
            ),

            query=request.query,

            standalone_query=result.get(
                "standalone_query",
                request.query
            ),

            answer=answer,

            source=(
                result.get("source")
                if result.get("is_relevant") == "yes"
                else None
            ),

            references=result.get(
                "references", []
            ),

            iteration_count=result.get(
                "iteration_count", 0
            ),

            visited_sources=result.get(
                "visited_sources", []
            ),

            disclaimer=(
                "This information is for educational "
                "purposes only and is not a substitute "
                "for professional medical advice."
            )
        )

    except HTTPException:

        raise

    except Exception:

        logger.exception("Medical API processing failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process medical question"
        )


# API health check
@router.get("/health")
def health_check():

    return {
        "status": "healthy",
        "service": "Agentic Medical AI Assistant",
        "version": "1.0.0"
    }
