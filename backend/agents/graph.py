from typing import TypedDict, Optional, List

class IPLBotState(TypedDict):
    query: str
    processed_query: str
    intent: str                               
    sql_result: Optional[dict]
    vector_result: Optional[list]
    web_result: Optional[str]
    confidence: str                       
    final_answer: str
    source: str                            
    cached: bool
