from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import json

# Load environment variables
load_dotenv()

# Initialize the Google Gemini chat model
chat_model = ChatGoogleGenerativeAI(model="models/gemini-1.5-flash")

def generate_recommendation_response(user_preferences, top_items):
    """
    Generate personalized recommendations based on user preferences and top items.

    Args:
        user_preferences (dict): The user's preferences.
        top_items (list): List of top items with their scores.

    Returns:
        str: A JSON string containing personalized recommendations.
    """
    # Prepare context from top items
    context = "\n".join([
    f"Title: {item.get('title', 'Unknown Title')}\nSnippet: {item.get('description', 'No description available')}\nURL: {item.get('url', '')}\n"
    for item, _ in top_items
    ])

    # Convert user preferences to JSON string
    pref_json = json.dumps(user_preferences if user_preferences else {})

    # Construct the prompt
    prompt = f"""
    You are an expert assistant. Given the user preferences and these items, generate a JSON array of personalized recommendations.

    User Preferences:
    {pref_json}

    Items:
    {context}

    Output a JSON array with objects having:
    title, snippet, url, relevance_score, personalized_reasoning.

    Example:
    [
      {{
        "title": "...",
        "snippet": "...",
        "url": "...",
        "relevance_score": 0.95,
        "personalized_reasoning": "..."
      }}
    ]
    """

    response = chat_model.invoke([{"role": "user", "content": prompt}])
    generated_text = response.content.strip()
    return generated_text
