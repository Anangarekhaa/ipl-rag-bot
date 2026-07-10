import re
import cohere
from backend.agents.state import IPLBotState
from backend.config import COHERE_API_KEY

class IntentRouter:
    def __init__(self):
        self.co = cohere.Client(COHERE_API_KEY)

    def classify_intent(self, state: IPLBotState) -> str:
        query = state["query"]
        processed_query = query.lower()
        web_keywords = ["live", "today", "current", "latest", "now", "news", "points table"]
        if any(keyword in processed_query for keyword in web_keywords):
            return "web"

        
        system_message = """
        Classify the following user query into one of these categories: sql, vector, hybrid, web.

        sql: simple factual stats (e.g., \"who scored most runs\", \"which team won in 2023\", \"top wicket takers\")
        vector: complex/semantic queries (e.g., \"tell me about Virat Kohli's IPL journey\", \"RCB squad history\")
        web: live/current queries (e.g., \"today's IPL match\", \"latest IPL news\", \"current points table\")
        hybrid: ambiguous complex queries that might need both SQL and vector search.

        Provide only the classification keyword (sql, vector, web, or hybrid) as your response.
        """

        try:
            chat_response = self.co.chat(
                model="command-r", 
                system=system_message,
                message=query, 
                temperature=0.1,
                max_tokens=10
            )
        
            classification = chat_response.text.strip().lower()

        if "sql" in classification:
            return "sql"
        elif "vector" in classification:
            return "vector"
        elif "web" in classification:
            return "web"
        elif "hybrid" in classification:
            return "hybrid"
            else:
                print(f"Warning: Unexpected classification result: {classification}. Defaulting to vector.")
            return "vector"
        except Exception as e:
            print(f"Cohere Chat API error during intent classification: {e}")
                                                  
            return "vector"

def intent_router_node(state: IPLBotState) -> IPLBotState:
    router = IntentRouter()
    intent = router.classify_intent(state)
    return {**state, "intent": intent, "processed_query": state["query"].lower()}

