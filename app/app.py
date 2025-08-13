from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd

# Your own modules
from user_query import SearchRequest, expand_query_with_chain
from data_embedding_cromadb import ChromaVectorStoreIncremental
from ranking_personalizing import rerank_candidates, UserPreferences
from response_generation import generate_recommendation_response

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# -------------------------------
# Load metadata and Chroma DB
# -------------------------------
try:
    metadata_db = pd.read_csv(r"C:\Users\Mrityunjay\Desktop\Book_recommendaded_system\Data\final_books_data.csv")

    vector_store = ChromaVectorStoreIncremental(
        persist_dir=r"C:\Users\Mrityunjay\Desktop\Book_recommendaded_system\Data\chroma_db",
        collection_name="books_collection"
    )
except Exception as e:
    raise RuntimeError(f"Failed to load Chroma DB collection or metadata database: {e}")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/recommendations")
async def get_recommendations(request: SearchRequest):
    # -------------------------------
    # Extract user preferences
    # -------------------------------
    prefs = request.user_preferences or UserPreferences()

    # -------------------------------
    # Expand user query
    # -------------------------------
    expanded_query_dict = expand_query_with_chain(request.query, prefs.model_dump())
    expanded_query = expanded_query_dict.get("expanded_query", request.query)
    print(f"🔍 Expanded Query: {expanded_query}")

    # -------------------------------
    # Search Chroma DB
    # -------------------------------
    search_results = vector_store.search(expanded_query, k=10)

    # -------------------------------
    # Map results to metadata
    # -------------------------------
    candidates = []
    distances = []

    for doc in search_results:
        # Assumes doc.metadata['id'] exists; fallback to parsing Book-Title
        book_title = doc.metadata.get("id", None)
        if not book_title:
            book_title = doc.page_content.split("|")[0].replace("Book-Title: ", "").strip()

        row = metadata_db[metadata_db['Book-Title'] == book_title].iloc[0]
        candidates.append({
            "title": row.get("Book-Title", ""),
            "target_gender": "female",
            "locations": [row.get("Location", "")],
            "tags": []
        })
        # Optional: similarity score from Chroma
        distances.append(getattr(doc, "score", 0))

    # -------------------------------
    # Rerank candidates
    # -------------------------------
    reranked_results = rerank_candidates(candidates, distances, prefs)
    top_results = reranked_results[:10]

    # -------------------------------
    # Generate LLM response
    # -------------------------------
    llm_response = generate_recommendation_response(prefs.model_dump(), top_results)

    return {"recommendations": llm_response}
