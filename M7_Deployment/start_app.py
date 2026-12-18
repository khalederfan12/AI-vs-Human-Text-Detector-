"""Preload PyTorch before Streamlit starts to avoid reinitialization by its watcher."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import torch
from streamlit.web.cli import main

sys.argv = ['streamlit','run',str(ROOT/'app.py'),'--server.fileWatcherType=none',*sys.argv[1:]]
main()
