from motor.motor_asyncio import AsyncIOMotorClient
import os
from dotenv import load_dotenv

load_dotenv()

MONGO_URL = os.getenv("MONGO_URL", "mongodb://localhost:27017")

print(f">>> MONGO_URL = {MONGO_URL}")

client = AsyncIOMotorClient(MONGO_URL)

db = client["mof_datalab"]
experiments_collection = db["experiments"]
conversations_collection = db["conversations"]