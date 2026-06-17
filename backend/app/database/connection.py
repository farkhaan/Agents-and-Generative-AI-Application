from motor.motor_asyncio import AsyncIOMotorClient
import os
import re
from dotenv import load_dotenv

load_dotenv()

MONGO_URL = os.getenv("MONGO_URL", "mongodb://localhost:27017")


def _redact(uri: str) -> str:
    """Mask the password in a Mongo connection string before logging it."""
    return re.sub(r"(://[^:/@]+:)([^@/]+)(@)", r"\1***\3", uri)


print(f">>> MONGO_URL = {_redact(MONGO_URL)}")

client = AsyncIOMotorClient(MONGO_URL)

db = client["mof_datalab"]
experiments_collection   = db["experiments"]
conversations_collection = db["conversations"]
documents_collection     = db["documents"]