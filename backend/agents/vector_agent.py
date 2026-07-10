from backend.agents.state import IPLBotState
from backend.tools.pinecone_tool import PineconeTool
from backend.tools.bm25_tool import BM25Tool
from backend.cache.redis_cache import RedisCache
import math
import hashlib


bm25_tool_instance = BM25Tool()
bm25_tool_instance.load_from_pinecone() 


pinecone_tool_instance = PineconeTool()

class VectorAgent:
    def __init__(self):
        self.pinecone_tool = pinecone_tool_instance
        self.bm25_tool = bm25_tool_instance
        self.cache = RedisCache()

    def _reciprocal_rank_fusion(self, pinecone_results: list, bm25_results: list, k: int = 60) -> list:
        fused_scores = {}
        id_to_content = {}

        for rank, item in enumerate(pinecone_results):
            item_id = item.get('id')
            metadata = item.get('metadata', {})
            text_content = metadata.get('text', '')

            if not item_id or not text_content:
                continue

            score = 1.0 / (k + rank + 1)
            fused_scores[item_id] = fused_scores.get(item_id, 0.0) + score
            id_to_content[item_id] = {"content": text_content, "source": "pinecone"}

        for rank, (text, _) in enumerate(bm25_results):
            bm25_key = hashlib.md5(text.encode()).hexdigest() 
            score = 1.0 / (k + rank + 1)

            fused_scores[bm25_key] = fused_scores.get(bm25_key, 0.0) + score

            if bm25_key not in id_to_content:
                id_to_content[bm25_key] = {"content": text, "source": "bm25"}
            else:
                
                if id_to_content[bm25_key]['source'] == 'pinecone':
                    pass 
                else:
                    id_to_content[bm25_key]['source'] = 'bm25' 

        sorted_fused_scores = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)

        final_results = []
        seen_content_hashes = set()

        for key, fused_score in sorted_fused_scores:
            content_info = id_to_content.get(key)
            if content_info:
                content = content_info["content"]
                content_hash = hashlib.md5(content.encode()).hexdigest()

                if content_hash not in seen_content_hashes:
                    final_results.append({
                        "content": content,
                        "score": fused_score,
                        "source": content_info["source"]
                    })
                    seen_content_hashes.add(content_hash)
                                                          
                    if len(final_results) >= 3:
                        break

        return final_results

    def run(self, state: IPLBotState) -> IPLBotState:
        query = state["query"]

        cached_result = self.cache.get(query)
        if cached_result and state["intent"] != "web":
            return {**state, "vector_result": cached_result["result"], "confidence": cached_result["confidence"], "cached": True, "source": "VECTOR"}

        query_vector = self.pinecone_tool.embed_query(query)
        pinecone_results = self.pinecone_tool.search(query_vector, top_k=5)

        bm25_results = self.bm25_tool.search(query, top_k=5)

        fused_results = self._reciprocal_rank_fusion(pinecone_results, bm25_results)

        confidence = "LOW"
        if fused_results:
            highest_score = fused_results[0]['score']
            sources = set(item['source'] for item in fused_results)

            if highest_score > 0.5 and len(sources) > 1:
                confidence = "HIGH"
            elif highest_score > 0.2:
                confidence = "MEDIUM"
            else:
                confidence = "LOW"

        cache_data = {"result": fused_results, "confidence": confidence}
        self.cache.set(query, cache_data, 86400)

        return {**state, "vector_result": fused_results, "confidence": confidence, "source": "VECTOR", "cached": False}

def vector_agent_node(state: IPLBotState) -> IPLBotState:
    agent = VectorAgent()
    return agent.run(state)

