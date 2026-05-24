import os
import requests
from duckduckgo_search import DDGS

def search_duckduckgo(query: str, max_results: int = 3) -> list:
    """Fallback search using DuckDuckGo."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
            return [
                {
                    "title": r.get("title", "No Title"),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", "No Description Available")
                }
                for r in results
            ]
    except Exception as e:
        print(f"Brave Fallback (DuckDuckGo search) error: {e}")
        return []

def search(query: str, max_results: int = 3) -> list:
    """
    Executes a web search on Brave Search API.
    Gracefully falls back to DuckDuckGo if BRAVE_SEARCH_API_KEY is not set or fails.
    """
    api_key = os.environ.get("BRAVE_SEARCH_API_KEY")
    if not api_key:
        print("BRAVE_SEARCH_API_KEY not found in env. Falling back to DuckDuckGo search.")
        return search_duckduckgo(query, max_results)

    url = "https://api.search.brave.com/res/v1/web/search"
    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
        "X-Subscription-Token": api_key
    }
    params = {
        "q": query,
        "count": max_results
    }
    
    try:
        response = requests.get(url, headers=headers, params=params, timeout=5)
        if response.status_code == 200:
            data = response.json()
            web_results = data.get("web", {}).get("results", [])
            return [
                {
                    "title": r.get("title", "No Title"),
                    "url": r.get("url", ""),
                    "snippet": r.get("description", "No Description Available")
                }
                for r in web_results
            ]
        else:
            print(f"Brave Search API failed with code {response.status_code}. Falling back to DuckDuckGo.")
            return search_duckduckgo(query, max_results)
    except Exception as e:
        print(f"Brave Search API exception: {e}. Falling back to DuckDuckGo.")
        return search_duckduckgo(query, max_results)

if __name__ == '__main__':
    # Smoke test the Brave search tool (falls back to DDG without key)
    print("Testing Search Tool...")
    res = search("boiling point of water at sea level")
    print(res)
