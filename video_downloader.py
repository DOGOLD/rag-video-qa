import os
import subprocess
import sys
import yt_dlp
from urllib.parse import urlparse

def is_youtube_url(url):
    parsed = urlparse(url)
    return "youtube.com" in parsed.netloc or "youtu.be" in parsed.netloc

def update_ytdlp():
    """确保 yt-dlp 是最新版本"""
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "yt-dlp"],
                      capture_output=True, check=True)
    except:
        pass

def download_youtube_video(url, output_dir, cookies_file=None):
    update_ytdlp()
    
    ydl_opts = {
        'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
        'outtmpl': os.path.join(output_dir, '%(title)s.%(ext)s'),
        'quiet': False,
        'no_warnings': False,
        'nocheckcertificate': True,
        'httporpoxy': os.getenv('HTTP_PROXY', ''),
        'httpsproxy': os.getenv('HTTPS_PROXY', ''),
    }

    if cookies_file and os.path.exists(cookies_file):
        ydl_opts['cookiefile'] = cookies_file

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            filename = ydl.prepare_filename(info)
            return filename
    except yt_dlp.utils.DownloadError as e:
        error_msg = str(e)
        if "Sign in to confirm you're not a bot" in error_msg or "confirm you're not a bot" in error_msg:
            raise Exception(f"YouTube 需要登录验证\n\n💡 解决方案：\n1. 在浏览器中登录 YouTube 账号\n2. 导出 cookies 文件\n3. 在下方上传 cookies 文件后重试")
        raise Exception(f"YouTube 下载失败: {str(e)}\n\n可能的原因：\n1. 视频不存在或已被删除\n2. 视频有地域限制\n3. 需要登录才能观看\n4. 网络连接问题")
    except Exception as e:
        raise Exception(f"下载视频时出错: {str(e)}")

def get_video_filename(url_or_path):
    if is_youtube_url(url_or_path):
        if "v=" in url_or_path:
            video_id = url_or_path.split("v=")[-1].split("&")[0]
        elif "youtu.be/" in url_or_path:
            video_id = url_or_path.split("youtu.be/")[-1].split("?")[0]
        else:
            video_id = url_or_path.split("/")[-1]
        return f"youtube_{video_id[:11]}"
    else:
        return os.path.splitext(os.path.basename(url_or_path))[0]
