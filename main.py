import os
import streamlit as st
import tempfile
import config
from config import VIDEO_DIR, INDEX_DIR, TRANSCRIPT_DIR, FRAMES_DIR
from video_downloader import is_youtube_url, download_youtube_video, get_video_filename
from audio_transcriber import AudioTranscriber, save_transcript, load_transcript
from frame_processor import FrameProcessor, save_frame_embeddings, load_frame_embeddings
from scene_segmenter import SceneSegmenter
from vector_index import VectorIndex, index_exists
from qa_engine import QAEngine
from sklearn.feature_extraction.text import TfidfVectorizer

st.set_page_config(page_title="长视频RAG问答系统", layout="wide")

st.title("📺 长视频RAG问答系统")

if "processed" not in st.session_state:
    st.session_state.processed = False
if "video_filename" not in st.session_state:
    st.session_state.video_filename = ""
if "video_path" not in st.session_state:
    st.session_state.video_path = ""
if "video_url" not in st.session_state:
    st.session_state.video_url = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "api_key" not in st.session_state:
    st.session_state.api_key = ""
if "base_url" not in st.session_state:
    st.session_state.base_url = "https://blazeai.boxu.dev/api/v1"

st.sidebar.header("设置")
st.session_state.api_key = st.sidebar.text_input("OpenAI API Key", type="password", value=st.session_state.api_key)
st.session_state.base_url = st.sidebar.text_input("API Base URL", value=st.session_state.base_url)

if "models" not in st.session_state:
    st.session_state.models = []
if "selected_model" not in st.session_state:
    st.session_state.selected_model = "gpt-4o"

if st.session_state.api_key and st.session_state.base_url:
    try:
        from openai import OpenAI
        client = OpenAI(api_key=st.session_state.api_key, base_url=st.session_state.base_url)
        models = client.models.list()
        available_models = [model.id for model in models.data]
        st.session_state.models = available_models
        
        if available_models:
            st.session_state.selected_model = st.sidebar.selectbox(
                "选择模型",
                available_models,
                index=available_models.index(st.session_state.selected_model) if st.session_state.selected_model in available_models else 0
            )
    except Exception as e:
        st.sidebar.warning(f"无法获取模型列表: {str(e)}")
else:
    st.sidebar.info("请输入 API Key 和 Base URL 来获取可用模型")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("视频输入")
    
    input_type = st.radio("选择输入方式", ["YouTube链接", "本地视频文件"])
    
    video_file = None
    video_url = ""
    
    if input_type == "YouTube链接":
        video_url = st.text_input("YouTube链接")
        cookies_file = st.file_uploader("上传YouTube Cookies文件（可选，用于绕过登录验证）", type=["txt", "netscape"])
    else:
        video_file = st.file_uploader("上传视频文件", type=["mp4", "mov", "avi", "mkv"])
        cookies_file = None
    
    if st.button("开始处理"):
        if input_type == "YouTube链接":
            if not video_url:
                st.error("请输入YouTube链接")
            else:
                with st.spinner("正在下载视频..."):
                    try:
                        # 保存 cookies 文件
                        cookies_path = None
                        if cookies_file:
                            cookies_path = os.path.join(VIDEO_DIR, "cookies.txt")
                            with open(cookies_path, "wb") as f:
                                f.write(cookies_file.getbuffer())
                        
                        video_path = download_youtube_video(video_url, VIDEO_DIR, cookies_path)
                        video_filename = get_video_filename(video_url)
                        st.session_state.video_path = video_path
                        st.session_state.video_filename = video_filename
                        st.session_state.video_url = video_url
                        st.success(f"视频下载完成: {video_filename}")
                    except Exception as e:
                        st.error(f"视频下载失败: {str(e)}")
                        st.info("💡 **建议解决方案：**")
                        st.info("1. **使用本地视频文件上传**（最稳定推荐）")
                        st.info("2. 如果确实需要下载YouTube视频，请：")
                        st.info("   - 在浏览器中登录YouTube账号")
                        st.info("   - 使用浏览器插件导出cookies")
                        st.info("   - 将cookies文件上传到系统（高级功能）")
        else:
            if not video_file:
                st.error("请上传视频文件")
            else:
                video_filename = get_video_filename(video_file.name)
                video_path = os.path.join(VIDEO_DIR, video_file.name)
                
                with open(video_path, "wb") as f:
                    f.write(video_file.getbuffer())
                
                st.session_state.video_path = video_path
                st.session_state.video_filename = video_filename
                st.session_state.video_url = ""
                st.success(f"视频上传完成: {video_filename}")
        
        if st.session_state.video_path:
            video_id = st.session_state.video_filename
            index_path = os.path.join(INDEX_DIR, video_id)
            
            if index_exists(index_path):
                st.info("检测到已有索引，直接加载...")
                st.session_state.processed = True
            else:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                status_text.text("初始化模型...")
                
                transcriber = AudioTranscriber(model_size=config.WHISPER_MODEL, device="cuda" if st.session_state.get("use_gpu", False) else "cpu")
                frame_processor = FrameProcessor(device="cuda" if st.session_state.get("use_gpu", False) else "cpu")
                segmenter = SceneSegmenter()
                
                def update_progress(progress, message):
                    progress_bar.progress(progress)
                    status_text.text(message)
                
                update_progress(5, "正在转录音频...")
                transcript_segments = transcriber.process_video(
                    st.session_state.video_path,
                    TRANSCRIPT_DIR,
                    progress_callback=lambda p, m: update_progress(int(p * 0.3), m)
                )
                
                transcript_path = os.path.join(TRANSCRIPT_DIR, f"{video_id}.json")
                save_transcript(transcript_segments, transcript_path)
                
                update_progress(35, "正在处理视频帧...")
                frame_embeddings, _ = frame_processor.process_video(
                    st.session_state.video_path,
                    FRAMES_DIR,
                    progress_callback=lambda p, m: update_progress(35 + int(p * 0.5), m)
                )
                
                frames_path = os.path.join(FRAMES_DIR, f"{video_id}.json")
                save_frame_embeddings(frame_embeddings, frames_path)
                
                update_progress(85, "正在进行场景分割...")
                scenes = segmenter.segment_scenes(transcript_segments, frame_embeddings)
                
                update_progress(95, "正在构建向量索引...")
                
                valid_scenes = [s for s in scenes if s["frame_embedding"] is not None]
                
                if not valid_scenes:
                    st.error("无法构建向量索引：没有有效的场景数据")
                else:
                    vector_index = VectorIndex(index_path)
                    vector_index.add_scenes(scenes)
                    
                    update_progress(100, "处理完成！")
                    st.session_state.processed = True
                    st.success("视频处理完成，可以开始提问了！")

with col2:
    st.subheader("视频播放")
    
    if st.session_state.video_path:
        if is_youtube_url(st.session_state.video_url):
            video_id = st.session_state.video_url.split("v=")[-1] if "v=" in st.session_state.video_url else st.session_state.video_url.split("/")[-1]
            embed_url = f"https://www.youtube.com/embed/{video_id}"
            st.markdown(f"""
                <iframe width="100%" height="400" src="{embed_url}" frameborder="0" allowfullscreen></iframe>
            """, unsafe_allow_html=True)
        else:
            video_file = open(st.session_state.video_path, "rb")
            video_bytes = video_file.read()
            st.video(video_bytes)

st.subheader("问答区域")

if st.session_state.processed:
    if not st.session_state.api_key:
        st.warning("请在左侧边栏设置 OpenAI API Key 才能使用问答功能")
    else:
        video_id = st.session_state.video_filename
        index_path = os.path.join(INDEX_DIR, video_id)
        vector_index = VectorIndex(index_path)
        
        qa_engine = QAEngine(
            vector_index,
            device="cuda" if st.session_state.get("use_gpu", False) else "cpu",
            api_key=st.session_state.api_key,
            base_url=st.session_state.base_url,
            model=st.session_state.selected_model
        )
        
        for msg in st.session_state.chat_history:
            st.chat_message(msg["role"]).write(msg["content"])
        
        user_question = st.chat_input("请输入关于视频内容的问题...")
    
    if user_question:
        if not st.session_state.api_key:
            st.error("请在侧边栏输入OpenAI API Key")
        else:
            st.chat_message("user").write(user_question)
            st.session_state.chat_history.append({"role": "user", "content": user_question})
            
            with st.spinner("正在检索相关场景..."):
                scenes = qa_engine.retrieve_scenes(user_question)
            
            with st.spinner("正在生成回答..."):
                answer, scenes = qa_engine.generate_answer(user_question, scenes)
            
            st.chat_message("assistant").write(answer)
            
            st.write("### 参考片段")
            for scene in scenes:
                start_time = qa_engine.format_timestamp(scene["start"])
                end_time = qa_engine.format_timestamp(scene["end"])
                
                if is_youtube_url(st.session_state.video_url):
                    video_id = st.session_state.video_url.split("v=")[-1] if "v=" in st.session_state.video_url else st.session_state.video_url.split("/")[-1]
                    time_link = f"https://www.youtube.com/watch?v={video_id}&t={int(scene['start'])}s"
                    st.markdown(f"**[{start_time} - {end_time}]({time_link})**")
                else:
                    st.markdown(f"**{start_time} - {end_time}**")
                
                st.write(scene["text"])
                st.write("---")
            
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
else:
    st.info("请先上传或输入视频，然后点击开始处理")

st.sidebar.markdown("---")
st.sidebar.markdown("### 使用说明")
st.sidebar.markdown("1. 输入YouTube链接或上传本地视频")
st.sidebar.markdown("2. 点击开始处理按钮")
st.sidebar.markdown("3. 等待处理完成（长视频可能需要较长时间）")
st.sidebar.markdown("4. 在问答区域输入问题")
st.sidebar.markdown("5. 点击时间戳可以跳转到视频对应位置")