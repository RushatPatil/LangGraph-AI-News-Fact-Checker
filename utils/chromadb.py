import os
from dotenv import load_dotenv
import chromadb
load_dotenv()

class ChromaDBclass:

    def __init__(self):
        self.path = "C:\Rushat\Coffee Sessions\Week-4\LangGraph\chroma_db" #./chroma_db" # C:\Rushat\Coffee Sessions\Week-4\LangGraph\chroma_db
        self.model_name = "text-embedding-3-large"
        self.collection_name = "fact_checks"

    def get_chroma_collection(self):
        chroma_client = chromadb.PersistentClient(path=self.path)
        openai_ef = chromadb.utils.embedding_functions.OpenAIEmbeddingFunction(model_name="text-embedding-3-large")
        collection = chroma_client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=openai_ef
        )

        return collection