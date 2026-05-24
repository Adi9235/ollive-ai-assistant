from duckduckgo_search import DDGS

def search(query: str, max_results: int = 3) -> list:
    """
    Executes a web search on DuckDuckGo and returns a list of results.
    Interface: search(query: str) -> List[{title: str, url: str, snippet: str}]
    """
    try:
        with DDGS() as ddgs:
            # Get the top search results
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
        print(f"Error during DuckDuckGo search execution: {e}")
        return []

if __name__ == '__main__':
    # Smoke test the search module
    print("Testing DuckDuckGo search...")
    res = search("boiling point of water at sea level")
    print(res)
