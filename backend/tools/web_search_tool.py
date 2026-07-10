import re
from duckduckgo_search import DDGS

class WebSearchTool:
    def __init__(self):
        self.ddgs = DDGS()

    def search(self, query: str, num_results: int = 2) -> str:
                                                                        
        escaped_query = re.escape(query)
        search_query = f"IPL {escaped_query} site:espncricinfo.com OR site:iplt20.com"
        results = self.ddgs.text(keywords=search_query, max_results=num_results)
        
        if not results:
            return "No web search results found."

        formatted_results = []
        for i, result in enumerate(results):
            formatted_results.append(f"Result {i+1}:\nTitle: {result.get('title', 'N/A')}\nURL: {result.get('href', 'N/A')}\nSnippet: {result.get('body', 'N/A')}")
        
        return "\n\n".join(formatted_results)
