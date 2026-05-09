import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import json
import ffmpeg
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration

class AudioTranscriber:
    def __init__(self, model_size="base", device="cpu", compute_type="int8"):
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        
        model_cache_dir = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface/hub"))
        
        available_models = [model_size, "base"]
        
        for size in available_models:
            local_model_path = os.path.join(model_cache_dir, f"models--openai--whisper-{size}", "snapshots", "main")
            
            if os.path.exists(local_model_path) and len(os.listdir(local_model_path)) > 0:
                print(f"Loading local model from: {local_model_path}")
                self.processor = WhisperProcessor.from_pretrained(local_model_path)
                self.model = WhisperForConditionalGeneration.from_pretrained(local_model_path).to(self.device)
                return
        
        model_name = f"openai/whisper-{model_size}"
        print(f"Downloading model {model_name}...")
        try:
            self.processor = WhisperProcessor.from_pretrained(model_name)
            self.model = WhisperForConditionalGeneration.from_pretrained(model_name).to(self.device)
        except Exception as e:
            print(f"Failed to download {model_name}, falling back to base model")
            fallback_model = "openai/whisper-base"
            self.processor = WhisperProcessor.from_pretrained(fallback_model)
            self.model = WhisperForConditionalGeneration.from_pretrained(fallback_model).to(self.device)
    
    def extract_audio(self, video_path, output_audio_path):
        try:
            import shutil
            
            # 优先在项目目录中查找
            project_dir = os.path.dirname(os.path.abspath(__file__))
            project_ffmpeg = os.path.join(project_dir, "ffmpeg", "bin", "ffmpeg.exe")
            ffmpeg_path = shutil.which("ffmpeg")
            
            if ffmpeg_path is None and os.path.exists(project_ffmpeg):
                ffmpeg_path = project_ffmpeg
            
            if ffmpeg_path is None:
                common_paths = [
                    "C:\\ffmpeg\\bin\\ffmpeg.exe",
                    "C:\\Program Files\\ffmpeg\\bin\\ffmpeg.exe",
                    "D:\\ffmpeg\\bin\\ffmpeg.exe",
                    project_ffmpeg
                ]
                for path in common_paths:
                    if os.path.exists(path):
                        ffmpeg_path = path
                        break
            
            if ffmpeg_path is None:
                raise RuntimeError(f"""
========================================
FFMPEG 未找到！

请将 ffmpeg 解压到项目目录：
{project_ffmpeg}

下载步骤：
1. 访问 https://ffmpeg.org/download.html
2. 点击 "Windows builds from gyan.dev"
3. 下载 ffmpeg-git-essentials.7z（约40MB）
4. 解压到 {os.path.join(project_dir, "ffmpeg")}
5. 确保文件路径为：{project_ffmpeg}
========================================
""")
            
            if not os.path.exists(video_path):
                raise FileNotFoundError(f"视频文件不存在: {video_path}")
            
            cmd = ffmpeg.input(video_path).output(output_audio_path, acodec="pcm_s16le", ac=1, ar=16000)
            cmd.run(quiet=True, cmd=ffmpeg_path)
            
            if not os.path.exists(output_audio_path):
                raise RuntimeError("音频文件未生成")
            
            return output_audio_path
        except Exception as e:
            raise RuntimeError(f"音频提取失败: {str(e)}")
    
    def transcribe(self, audio_path, segment_duration=30, language="zh"):
        import wave
        import numpy as np
        
        with wave.open(audio_path, 'rb') as wf:
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            audio_data = wf.readframes(n_frames)
            audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
        
        duration = len(audio_array) / sample_rate
        chunk_size = 30 * sample_rate  
        transcript_segments = []
        current_time = 0.0
        
        while current_time < duration:
            end_time = min(current_time + 30, duration)
            start_idx = int(current_time * sample_rate)
            end_idx = int(end_time * sample_rate)
            
            chunk = audio_array[start_idx:end_idx]
            
            input_features = self.processor(chunk, sampling_rate=sample_rate, return_tensors="pt").input_features
            input_features = input_features.to(self.device)
            
            predicted_ids = self.model.generate(input_features, max_length=1024, language=language)
            
            transcription = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            transcription = transcription.strip()
            
            if transcription:
                transcript_segments.append({
                    "text": transcription,
                    "start": round(current_time, 2),
                    "end": round(end_time, 2)
                })
            
            current_time += 30
        
        return transcript_segments
    
    def process_video(self, video_path, output_dir, progress_callback=None):
        audio_path = os.path.join(output_dir, "audio.wav")
        
        if progress_callback:
            progress_callback(0, "正在提取音频...")
        
        self.extract_audio(video_path, audio_path)
        
        if progress_callback:
            progress_callback(25, "正在转录音频...")
        
        segments = self.transcribe(audio_path)
        
        if progress_callback:
            progress_callback(100, "转录完成")
        
        os.remove(audio_path)
        
        return segments

def save_transcript(segments, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(segments, f, ensure_ascii=False, indent=2)

def load_transcript(input_path):
    with open(input_path, "r", encoding="utf-8") as f:
        return json.load(f)