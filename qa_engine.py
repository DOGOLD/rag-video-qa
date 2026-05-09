import clip
import torch
import numpy as np
from openai import OpenAI
import os

class QAEngine:
    def __init__(self, vector_index, device="cpu", api_key=None, base_url=None, model="gpt-4o"):
        self.vector_index = vector_index
        self.device = device
        self.model = model
        self.clip_model, _ = clip.load("ViT-L/14", device=device)
        
        api_key = api_key if api_key else os.getenv("OPENAI_API_KEY")
        base_url = base_url if base_url else os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        
        self.client = OpenAI(api_key=api_key, base_url=base_url)
    
    def compute_query_embedding(self, question):
        text = clip.tokenize([question]).to(self.device)
        with torch.no_grad():
            embedding = self.clip_model.encode_text(text)
        return embedding.cpu().numpy().flatten()
    
    def retrieve_scenes(self, question, top_k=3):
        query_emb = self.compute_query_embedding(question)
        results = self.vector_index.query(query_emb, top_k=top_k)
        
        scenes = []
        for i in range(len(results["ids"][0])):
            scenes.append({
                "text": results["metadatas"][0][i]["text"],
                "start": results["metadatas"][0][i]["start"],
                "end": results["metadatas"][0][i]["end"],
                "distance": results["distances"][0][i]
            })
        
        return scenes
    
    def generate_answer(self, question, scenes):
        context = ""
        for scene in scenes:
            start_time = self.format_timestamp(scene["start"])
            end_time = self.format_timestamp(scene["end"])
            context += f"【{start_time} - {end_time}】\n{scene['text']}\n\n"
        
        prompt = f"""你是一个视频内容问答助手。根据以下视频片段的转录文本，回答用户的问题。

视频片段内容（包含时间戳）：
{context}

用户问题：{question}

请根据上述内容回答问题，回答中必须引用相关片段的时间戳（格式如【00:05:30】）。如果信息不足或问题与视频内容无关，请说明。
"""
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "你是一个专业的视频内容问答助手，擅长根据提供的视频转录文本回答问题。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3
        )
        
        return response.choices[0].message.content, scenes
    
    def format_timestamp(self, seconds):
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        else:
            return f"{minutes:02d}:{secs:02d}"