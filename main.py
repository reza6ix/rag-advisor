import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import documents, query
from config import get_settings
from dependencies import get_vector_store, init_dependencies
from models.schemas import ChromaStats, HealthResponse

logging.basicConfig(
    level=get_settings().log_level,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up — initialising singletons…")
    init_dependencies()
    logger.info("All singletons ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Verlo RAG API",
    version="1.0.0",
    description="Retrieval-Augmented Generation for financial advisor documents.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(query.router)


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health(store=Depends(get_vector_store)) -> HealthResponse:
    stats = store.get_collection_stats()
    return HealthResponse(
        status="ok",
        chroma_stats=ChromaStats(**stats),
        model="llama-3.3-70b-versatile",
    )
