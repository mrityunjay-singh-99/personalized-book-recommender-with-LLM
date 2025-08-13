import os
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
from data_loader import load_and_merge_data
from data_preprocessing import preprocess_books_data
from data_embedding_cromadb import embed_and_store_in_chroma, ChromaVectorStoreIncremental, embed_query
from user_query import expand_query_with_chain
from ranking_personalizing import rerank_candidates, UserPreferences
from response_generation import generate_recommendation_response

if __name__ == "__main__":
    # -------------------------------
    # Step 1: Load & preprocess data
    # -------------------------------
    DATA_DIR = r"C:\Users\Mrityunjay\Desktop\Book_recommendaded_system\Data"
    
    merged_df_path = load_and_merge_data(DATA_DIR)
    print(f"📂 Merged data loaded from: {merged_df_path}")

    output_file_path = os.path.join(DATA_DIR, "final_books_data.csv")
    processed_df_path = preprocess_books_data(merged_df_path, output_file_path)
    print(f"✅ Preprocessed data saved to: {processed_df_path}")

    # -------------------------------
    # Step 2: Embed & store in Chroma
    # -------------------------------
    columns_to_embed = [
        "Book-Title",
        "Book-Author",
        "Publisher",
        "Book-Description",
        "Genre",
        "Keywords",
        "Location"
    ]

    chroma_dir = os.path.join(DATA_DIR, "chroma_db")

    embed_and_store_in_chroma(
        file_path=processed_df_path,
        columns=columns_to_embed,
        chunk_size=500,
        persist_dir=chroma_dir,
        collection_name="books_collection"
    )

    # -------------------------------
    # Step 3: Initialize Chroma vector store
    # -------------------------------
    vector_store = ChromaVectorStoreIncremental(
        persist_dir=chroma_dir,
        collection_name="books_collection"
    )

    # -------------------------------
    # Step 4: Example query & user prefs
    # -------------------------------
    sample_query = "best sci-fi books"
    user_prefs = UserPreferences(
        gender="female",
        location="San Francisco",
        interests=["space exploration", "dystopian futures"]
    )

    # Expand query using LangChain
    expanded_query_dict = expand_query_with_chain(
        query=sample_query,
        preferences=user_prefs.model_dump()
    )
    expanded_query = expanded_query_dict.get("expanded_query", sample_query)
    print(f"🔍 Expanded Query: {expanded_query}")

    # -------------------------------
    # Step 5: Search Chroma
    # -------------------------------
    search_results = vector_store.search(expanded_query, k=3)

    # Load metadata
    df = pd.read_csv(processed_df_path)

    # Map Chroma results to metadata safely using metadata (fallback to page_content)
    candidates = []
    for doc in search_results:
        book_title = doc.metadata.get("title") if doc.metadata and "title" in doc.metadata else doc.page_content.split("|")[0].replace("Book-Title: ", "").strip()
        row = df[df["Book-Title"] == book_title].iloc[0]
        candidates.append({
            "title": row["Book-Title"],
            "target_gender": user_prefs.gender,
            "locations": [row["Location"]],
            "tags": row.get("Keywords", "").split(",") if "Keywords" in row else []
        })

    # -------------------------------
    # Step 6: Rerank candidates
    # -------------------------------
    # Use dummy distances if Chroma does not provide scores
    distances = [0] * len(candidates)
    reranked_results = rerank_candidates(candidates, distances, user_prefs)

    print("📊 Final Reranked Recommendations:")
    for item, score in reranked_results:
        print(f"{item['title']} - Combined Score: {score}")

    # -------------------------------
    # Step 7: Generate Gemini LLM response
    # -------------------------------
    top_items_for_llm = reranked_results[:2]
    gemini_output = generate_recommendation_response(user_prefs.model_dump(), top_items_for_llm)
    print("🤖 Gemini Recommendations:\n", gemini_output)
