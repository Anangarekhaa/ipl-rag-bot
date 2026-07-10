from backend.agents.state import IPLBotState
from backend.tools.web_search_tool import WebSearchTool

class WebAgent:
    def __init__(self):
        self.web_search_tool = WebSearchTool()

    def run(self, state: IPLBotState) -> IPLBotState:
        query = state["query"]
        
        
        results = self.web_search_tool.search(query, num_results=2)

        confidence = "HIGH" if "No web search results found" not in results else "LOW"

        return {**state, "web_result": results, "confidence": confidence, "source": "WEB", "cached": False}

def web_agent_node(state: IPLBotState) -> IPLBotState:
    agent = WebAgent()
    return agent.run(state)
