import redis
import json
import hashlib
from backend.config import REDIS_HOST, REDIS_PORT

class RedisCache:
    def __init__(self):
        self.client = redis.StrictRedis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)

    def _generate_key(self, query: str) -> str:
        return hashlib.md5(query.encode('utf-8')).hexdigest()

    def get(self, query: str):
        key = self._generate_key(query)
        data = self.client.get(key)
        if data:
            return json.loads(data)
        return None

    def set(self, query: str, data, ttl: int):
        key = self._generate_key(query)
        self.client.setex(key, ttl, json.dumps(data))

    def delete(self, query: str):
        key = self._generate_key(query)
        self.client.delete(key)
