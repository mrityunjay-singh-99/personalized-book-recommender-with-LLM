from pydantic import BaseModel
from typing import List, Optional

class UserPreferences(BaseModel):
    gender: Optional[str]
    location: Optional[str]
    age: Optional[int] = None
    interests: Optional[List[str]]


def normalize_distances(distances):
    """Normalize FAISS distances to [0, 1] range."""
    if not distances:
        return []
    min_d, max_d = min(distances), max(distances)
    return [(d - min_d) / (max_d - min_d) if max_d != min_d else 0 for d in distances]

def personalization_score(item, user_preferences):
    """
    Calculate a personalization score for an item based on user preferences.
    """
    score = 0.0
    if not user_preferences:
        return score

    # Gender match
    if user_preferences.gender and item.get('target_gender', '').lower() == user_preferences.gender.lower():
        score += 0.3

    # Location match 
    if user_preferences.location and any(
        loc.lower() == user_preferences.location.lower() for loc in item.get('locations', [])
    ):
        score += 0.3

    # Interest match
    if user_preferences.interests:
        user_interests = set([i.lower() for i in user_preferences.interests])
        item_tags = set([t.lower() for t in item.get('tags', [])])
        intersect = user_interests.intersection(item_tags)
        if user_interests:
            score += 0.4 * (len(intersect) / len(user_interests))

    return round(score, 4)  # Round for cleaner output


def rerank_candidates(candidates, distances, user_preferences, semantic_weight=0.7, personalization_weight=0.3):
    """
    Rerank candidates based on semantic similarity and personalization scores.
    """
    ranked = []
    norm_dists = normalize_distances(distances)
    
    for item, norm_dist in zip(candidates, norm_dists):
        semantic_score = 1 - norm_dist  # Now safely in [0, 1]
        p_score = personalization_score(item, user_preferences)
        combined_score = semantic_weight * semantic_score + personalization_weight * p_score
        ranked.append((item, round(combined_score, 4)))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked
