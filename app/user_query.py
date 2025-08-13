from typing import List, Optional
from pydantic import BaseModel
from dotenv import load_dotenv
import json

# LangChain imports 
from langchain.prompts import ChatPromptTemplate

# Google Generative AI model 
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables 
load_dotenv()

# ---------- Pydantic Models ----------
class UserPreferences(BaseModel):
    gender: Optional[str]
    location: Optional[str]
    age: Optional[int]
    interests: Optional[List[str]]

class SearchRequest(BaseModel):
    query: str
    user_preferences: Optional[UserPreferences]

# ---------- LLM Setup ----------
chat_model = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",  
    temperature=0.7
)

# ---------- Function to Expand Query ----------
def expand_query_with_chain(query: str, preferences: dict):
    prompt = ChatPromptTemplate.from_template(
        """
        You are a helpful assistant that expands search queries for better results.
        Original Query: {query}
        User Preferences: {preferences}
        
        Provide an expanded version of the query that includes relevant context.
        """
    )

    chain = prompt | chat_model
    result = chain.invoke({
        "query": query,
        "preferences": json.dumps(preferences)
    })
    return {"expanded_query": result.content.strip()}
