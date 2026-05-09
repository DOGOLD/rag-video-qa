import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import json
import cv2
import clip
import torch
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

class FrameProcessor:
    def __init__(self, device="cpu"):
        self.device = device
        self.model, self.preprocess = clip.load("ViT-L/14", device=device)
        self.lock = threading.Lock()
    
    def extract_frames(self, video_path, output_dir, interval=2, progress_callback=None):
        os.makedirs(output_dir, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频文件: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total_duration = total_frames / fps if total_frames > 0 else 0
        
        frame_interval = int(fps * interval)
        
        frames_info = []
        frame_count = 0
        saved_count = 0
        failed_count = 0
        
        max_frames = 500
        max_duration = 3600
        
        while cap.isOpened() and saved_count < max_frames:
            ret, frame = cap.read()
            
            if not ret:
                failed_count += 1
                if failed_count > 100:
                    break
                continue
            
            failed_count = 0
            
            current_time = frame_count / fps
            if current_time > max_duration:
                break
            
            if frame_count % frame_interval == 0:
                timestamp = current_time
                frame_path = os.path.join(output_dir, f"frame_{saved_count:06d}.jpg")
                
                cv2.imwrite(frame_path, frame)
                
                frames_info.append({
                    "path": frame_path,
                    "timestamp": round(timestamp, 2)
                })
                
                saved_count += 1
                
                if progress_callback and saved_count % 10 == 0:
                    if total_frames > 0:
                        progress = int((frame_count / total_frames) * 25)
                    else:
                        progress = int((saved_count / max_frames) * 25)
                    progress_callback(50 + min(progress, 25), f"正在抽取帧 {saved_count}")
            
            frame_count += 1
        
        cap.release()
        
        if progress_callback:
            progress_callback(75, f"帧抽取完成，共 {saved_count} 帧")
        
        return frames_info, total_duration
    
    def compute_embeddings(self, frames_info, batch_size=2, progress_callback=None):
        embeddings = []
        
        total_frames = len(frames_info)
        
        if total_frames == 0:
            return embeddings
        
        for batch_start in range(0, total_frames, batch_size):
            batch_end = min(batch_start + batch_size, total_frames)
            batch_frames = frames_info[batch_start:batch_end]
            
            images = []
            for frame_info in batch_frames:
                try:
                    image = Image.open(frame_info["path"]).convert("RGB")
                    images.append(self.preprocess(image))
                except Exception as e:
                    print(f"警告：无法处理帧 {frame_info['path']}: {e}")
            
            if len(images) > 0:
                image_input = torch.stack(images).to(self.device)
                
                with torch.no_grad():
                    batch_embeddings = self.model.encode_image(image_input)
                
                for i, frame_info in enumerate(batch_frames):
                    if i < len(batch_embeddings):
                        embeddings.append({
                            "timestamp": frame_info["timestamp"],
                            "embedding": batch_embeddings[i].cpu().numpy().flatten()
                        })
                
                del image_input
                del batch_embeddings
                if self.device == "cuda":
                    torch.cuda.empty_cache()
            
            for frame_info in batch_frames:
                try:
                    os.remove(frame_info["path"])
                except:
                    pass
            
            if progress_callback:
                progress = int((batch_end / total_frames) * 20)
                progress_callback(75 + progress, f"正在计算帧特征 {batch_end}/{total_frames}")
        
        return embeddings
    
    def process_video(self, video_path, output_dir, progress_callback=None):
        import tempfile
        
        with tempfile.TemporaryDirectory() as frames_dir:
            if progress_callback:
                progress_callback(50, "正在抽取视频帧...")
            
            frames_info, total_duration = self.extract_frames(video_path, frames_dir, progress_callback=progress_callback)
            
            if progress_callback:
                progress_callback(75, "正在计算帧特征...")
            
            frame_embeddings = self.compute_embeddings(frames_info, progress_callback=progress_callback)
        
        if progress_callback:
            progress_callback(100, "帧处理完成")
        
        return frame_embeddings, total_duration

def save_frame_embeddings(embeddings, output_path):
    data = [{
        "timestamp": e["timestamp"],
        "embedding": e["embedding"].tolist()
    } for e in embeddings]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f)

def load_frame_embeddings(input_path):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [{
        "timestamp": e["timestamp"],
        "embedding": np.array(e["embedding"])
    } for e in data]
