
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from summarizer import summarize

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="AI Website Summarizer API",
    description="Website summarisation using Groq AI",
    version="1.0"
)

app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://saravanabst-ai-website-summarizer.hf.space"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class SummaryRequest(BaseModel):
    url: HttpUrl


@app.get("/")
def home():
    return {
        "message": "AI Website Summarizer API is running"
    }


@app.post("/summarize")
@limiter.limit("5/minute")
def create_summary(
    request: Request,
    summary_request: SummaryRequest
):
    try:
        result = summarize(str(summary_request.url))

        if result.startswith("Could not fetch website:"):
            raise HTTPException(
                status_code=400,
                detail=result
            )

        return {"summary": result}

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to generate summary. Please try again."
        )
