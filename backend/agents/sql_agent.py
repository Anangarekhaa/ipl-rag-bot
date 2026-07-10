import cohere
from backend.agents.state import IPLBotState
from backend.tools.sql_tool import SQLTool
from backend.cache.redis_cache import RedisCache
from backend.config import COHERE_API_KEY, SQL_TABLE_NAMES
import json

class SQLAgent:
    def __init__(self):
        self.co = cohere.Client(COHERE_API_KEY)
        self.sql_tool = SQLTool()
        self.cache = RedisCache()
        self.table_schemas = self._get_all_table_schemas()

    def _get_all_table_schemas(self):
        schemas = {}
        for table_name in SQL_TABLE_NAMES:
            schemas[table_name] = self.sql_tool.get_table_schema(table_name)
        return schemas

    def _nl_to_sql(self, natural_language_query: str) -> str:
        schema_info = "\n".join([f"Table {name}: {schema}" for name, schema in self.table_schemas.items()])
        
        
        system_message = f"""
You are an expert in converting English questions to SQL queries for a MySQL database.
        The database has the following tables and schemas:

        {schema_info}

        Given the above schema, convert the following natural language query to a SQL query.
        Only return the SQL query, do not include any other text or explanations.
        """
        
        try:
            chat_response = self.co.chat(
                model="command-r", 
                system=system_message,
                message=natural_language_query,
                temperature=0.1,
                max_tokens=200
            )
            sql_query = chat_response.text.strip()
            if sql_query.lower().startswith(("select", "show", "describe", "explain")):
                return sql_query
            else:
                print(f"Warning: Generated SQL query does not start with a valid command: {sql_query}")
                return ""
        except Exception as e:
            print(f"Cohere Chat API error during NL to SQL conversion: {e}")
            return ""

    def run(self, state: IPLBotState) -> IPLBotState:
        query = state["query"]
        
        
        cached_result = self.cache.get(query)
        if cached_result and state["intent"] != "web":
            return {**state, "sql_result": cached_result["result"], "confidence": cached_result["confidence"], "cached": True, "source": "SQL"}

        sql_query = self._nl_to_sql(query)
        print(f"Generated SQL: {sql_query}")

        if not sql_query:
            
            return {**state, "sql_result": None, "confidence": "LOW", "source": "LLM", "cached": False}

        result = self.sql_tool.execute_query(sql_query)
        
        confidence = "LOW"
       
        if isinstance(result, list) and result:
            confidence = "HIGH"
        elif isinstance(result, dict) and "message" in result:
             confidence = "HIGH"
        elif not result: 
             confidence = "LOW"

        cache_data = {"result": result, "confidence": confidence}
        self.cache.set(query, cache_data, 3600)

        return {**state, "sql_result": result, "confidence": confidence, "source": "SQL", "cached": False}


def sql_agent_node(state: IPLBotState) -> IPLBotState:
    agent = SQLAgent()
    return agent.run(state)
