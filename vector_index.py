import os
import numpy as np
import chromadb
from chromadb.config import Settings

class VectorIndex:
    def __init__(self, index_dir, collection_name="video_scenes"):
        self.client = chromadb.PersistentClient(path=index_dir, settings=Settings(anonymized_telemetry=False))
        self.collection = self.client.get_or_create_collection(collection_name)
    
    def add_scenes(self, scenes, text_embedding_model=None):
        ids = []
        embeddings = []
        metadatas = []
        
        for scene in scenes:
            if scene["frame_embedding"] is not None:
                emb = scene["frame_embedding"]
            else:
                continue
            
            ids.append(f"scene_{scene['scene_id']}")
            embeddings.append(emb.tolist())
            metadatas.append({
                "scene_id": int(scene["scene_id"]),
                "start": float(scene["start"]),
                "end": float(scene["end"]),
                "text": str(scene["text"])
            })
        
        if ids:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas
            )
    
    def query(self, query_embedding, top_k=3):
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )
        return results
    
    def get_all_scenes(self):
        results = self.collection.get()
        return results
    
    def count(self):
        return self.collection.count()
    
    def reset(self):
        self.collection.delete(self.collection.get()["ids"])

def index_exists(index_dir, collection_name="video_scenes"):
    try:
        client = chromadb.PersistentClient(path=index_dir, settings=Settings(anonymized_telemetry=False))
        collections = client.list_collections()
        return any(col.name == collection_name for col in collections)
    except:
        return False