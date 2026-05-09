import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity

class SceneSegmenter:
    def __init__(self, max_scenes=50, similarity_threshold=0.7):
        self.max_scenes = max_scenes
        self.similarity_threshold = similarity_threshold
    
    def segment_scenes(self, transcript_segments, frame_embeddings):
        if not transcript_segments or not frame_embeddings:
            return []
        
        frame_timestamps = np.array([f["timestamp"] for f in frame_embeddings])
        frame_embs = np.array([f["embedding"] for f in frame_embeddings])
        
        scene_frames = []
        for seg in transcript_segments:
            start, end = seg["start"], seg["end"]
            mask = (frame_timestamps >= start) & (frame_timestamps <= end)
            if np.any(mask):
                avg_emb = np.mean(frame_embs[mask], axis=0)
                scene_frames.append({
                    "start": start,
                    "end": end,
                    "text": seg["text"],
                    "frame_embedding": avg_emb
                })
            else:
                scene_frames.append({
                    "start": start,
                    "end": end,
                    "text": seg["text"],
                    "frame_embedding": None
                })
        
        valid_scenes = [s for s in scene_frames if s["frame_embedding"] is not None]
        if len(valid_scenes) <= 1:
            return [{"scene_id": 0, "start": s["start"], "end": s["end"], "text": s["text"], "frame_embedding": s["frame_embedding"]} for s in scene_frames]
        
        embeddings = np.array([s["frame_embedding"] for s in valid_scenes])
        similarities = cosine_similarity(embeddings)
        
        n_scenes = min(self.max_scenes, len(valid_scenes))
        clustering = AgglomerativeClustering(n_clusters=n_scenes, metric='precomputed', linkage='average')
        clustering.fit(1 - similarities)
        
        labels = clustering.labels_
        scenes = []
        current_scene_id = 0
        
        for i, scene in enumerate(scene_frames):
            if scene["frame_embedding"] is not None:
                idx = [j for j, s in enumerate(valid_scenes) if s["start"] == scene["start"]][0]
                scene["scene_id"] = labels[idx]
            else:
                scene["scene_id"] = current_scene_id
                current_scene_id += 1
        
        merged_scenes = {}
        for scene in scene_frames:
            sid = scene["scene_id"]
            if sid not in merged_scenes:
                merged_scenes[sid] = {
                    "scene_id": sid,
                    "start": scene["start"],
                    "end": scene["end"],
                    "text": scene["text"],
                    "frame_embedding": scene["frame_embedding"]
                }
            else:
                merged_scenes[sid]["end"] = scene["end"]
                merged_scenes[sid]["text"] += " " + scene["text"]
                if scene["frame_embedding"] is not None:
                    if merged_scenes[sid]["frame_embedding"] is None:
                        merged_scenes[sid]["frame_embedding"] = scene["frame_embedding"]
                    else:
                        merged_scenes[sid]["frame_embedding"] = (merged_scenes[sid]["frame_embedding"] + scene["frame_embedding"]) / 2
        
        return sorted(merged_scenes.values(), key=lambda x: x["start"])