import os
import subprocess

os.environ["HF_HOME"] = r"D:\RAG问答系统\data\models"
os.environ["STREAMLIT_SERVER_HEADLESS"] = "true"
os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

subprocess.run(["streamlit", "run", "main.py"])