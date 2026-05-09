import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
VIDEO_DIR = os.path.join(DATA_DIR, "videos")
INDEX_DIR = os.path.join(DATA_DIR, "indexes")
TRANSCRIPT_DIR = os.path.join(DATA_DIR, "transcripts")
FRAMES_DIR = os.path.join(DATA_DIR, "frames")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)
os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
os.makedirs(FRAMES_DIR, exist_ok=True)

WHISPER_MODEL = "large-v3"
CLIP_MODEL = "ViT-L/14"

CHROMA_COLLECTION_NAME = "video_scenes"
EMBEDDING_DIM = 768

MAX_SCENES = 50
SIMILARITY_THRESHOLD = 0.7

OPENAI_BASE_URL = "https://blazeai.boxu.dev/api/v1"

MODEL_CACHE_DIR = os.path.join(DATA_DIR, "models")
os.makedirs(MODEL_CACHE_DIR, exist_ok=True)

os.environ["HF_HOME"] = MODEL_CACHE_DIR
os.environ["TRANSFORMERS_CACHE"] = MODEL_CACHE_DIR