import cohere
from backend.agents.state import IPLBotState
from backend.config import COHERE_API_KEY

class ResponseAgent:
    def __init__(self):
        self.co = cohere.Client(COHERE_API_KEY)

    def _format_answer(self, state: IPLBotState) -> str:
        intent = state["intent"]
        
        if intent == "sql":
            result = state["sql_result"]
            if state["confidence"] == "HIGH":
                if isinstance(result, list):
                    formatted_result = []
                    for row in result:
                        if isinstance(row, dict):
                            formatted_result.append(" ".join([f"{k}: {v}" for k, v in row.items()]))
                        else:
                            formatted_result.append(str(row))
                    return "\n".join(formatted_result)
                else:
                    return str(result)
            else:
                pass
        elif intent == "vector":
            result = state["vector_result"]
            if state["confidence"] != "LOW":
                if state["confidence"] == "HIGH":
                    content_list = [item.get('content', '') for item in result]
                    return " ".join(filter(None, content_list))
                else:
                    pass
            else:
                pass
        elif intent == "web":
            result = state["web_result"]
            if state["confidence"] == "HIGH":
                return result
            else:
                pass
        
        system_message = f"Synthesize an answer to the following query based on the available information. If no relevant information is found, respond with 'Data not available for this query.'."
        user_message = f"Query: {state['query']}"
        
        sql_res = state.get('sql_result')
        if sql_res and (intent == 'sql' and state['confidence'] != 'HIGH' or intent == 'hybrid'):
             user_message += f"\nSQL Result: {sql_res}"
        
        vector_res = state.get('vector_result')
        if vector_res and (intent == 'vector' and state['confidence'] != 'HIGH' or intent == 'hybrid'):
            vector_content = [item.get('content', '') for item in vector_res]
            user_message += f"\nVector Result: {' '.join(filter(None, vector_content))}"

        web_res = state.get('web_result')
        if web_res and intent == 'web' and state['confidence'] != 'HIGH':
            user_message += f"\nWeb Result: {web_res}"
            
        try:
            response = self.co.chat(
                model="command-r",
                system=system_message,
                message=user_message,
                max_tokens=300,
                temperature=0.5
            )
            generated_text = response.text.strip()
            
            if "Data not available for this query." in generated_text:
                 if not sql_res and not vector_res and not web_res:
                     return "Data not available for this query."
                 return generated_text
            else:
                return generated_text

        except Exception as e:
            print(f"Cohere Chat API error during LLM synthesis: {e}")
            return "Data not available for this query."

    def run(self, state: IPLBotState) -> IPLBotState:
        final_answer = self._format_answer(state)
        source = state.get("source", "LLM")
        confidence = state.get("confidence", "LOW")
        cached = state.get("cached", False)

        if not final_answer or "Data not available for this query." in final_answer:
             sql_data = state.get('sql_result')
             vector_data = state.get('vector_result')
             web_data = state.get('web_result')
             
             if not sql_data and not vector_data and not web_data:
                 final_answer = "Data not available for this query."
                 source = "LLM"
                 confidence = "LOW"
             elif final_answer and final_answer != "Data not available for this query.":
                 source = "LLM"
             
        return {
            **state,
            "final_answer": final_answer,
            "source": source,
            "confidence": confidence,
            "cached": cached
        }

def response_agent_node(state: IPLBotState) -> IPLBotState:
    agent = ResponseAgent()
    return agent.run(state)
