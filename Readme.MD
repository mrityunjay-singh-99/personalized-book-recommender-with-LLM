# Book Recommendation System

A powerful book recommendation system that leverages **Google Generative AI embeddings**, **Chroma vector database**, and **LangChain** for personalized and context-aware recommendations.

---

## Features

- **Chunked CSV Embedding** – Efficiently embed large CSV files into Chroma DB, enabling scalable and fast retrieval.
- **Query Expansion** – Uses LangChain to expand user queries for better search results.
- **Personalized Reranking** – Ranks candidate books based on user preferences such as gender, location, interests, and age.
- **LLM-Generated Recommendations** – Generates natural language book recommendations using large language models (Gemini/OpenAI).
- **Chroma DB Integration** – Stores embeddings for fast semantic similarity search.
- **Frontend Interface** – Simple FastAPI frontend for querying and displaying results.

---

## Project Structure

book_recommendation_system/
│
├── app/
│   ├── main.py                     # FastAPI application
│   ├── data_embedding_cromadb.py   # Chroma DB embedding & storage pipeline
│   ├── user_query.py               # Query expansion module
│   ├── ranking_personalizing.py    # Candidate reranking & user preferences
│   ├── response_generation.py      # LLM response generation
│   └── templates/
│       └── index.html              # Frontend template for FastAPI
│
├── Data/
│   ├── final_books_data.csv        # Preprocessed book metadata
│   └── chroma_db/                  # Persisted Chroma DB directory
│
├── requirements.txt                # Python dependencies
├── README.md                        # Project documentation
└── .env                            # API keys (Google GenAI, etc.)


## Install dependencies
pip install -r requirements.txt

## Configure API keys
GOOGLE_API_KEY=your_google_api_key
OPENAI_API_KEY=your_openai_api_key

## Prepare data
Place your CSV files in Data/ folder.
Run the preprocessing pipeline in main.py to generate final_books_data.csv.

## Embed and store book data in Chroma DB
python app/main.py

## Technologies & Libraries
Python – Core programming language

Pandas – Data manipulation

LangChain – Query expansion and retrieval chains

Google Generative AI – Embedding model

Chroma DB – Vector database for semantic search

FastAPI – Web framework for serving recommendations

Pydantic – User preferences and data validation


## Future Improvements
Integrate real-time distance scoring from Chroma embeddings for more accurate reranking.

Add support for multiple embedding models (OpenAI, Gemini) dynamically.

Expand frontend with interactive filtering and search features.

Enable incremental updates to the Chroma DB for new books without reprocessing the entire dataset.

