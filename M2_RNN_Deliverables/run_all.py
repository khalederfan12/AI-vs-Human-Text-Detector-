"""Usage: python run_all.py <raw|preprocessed> <data_dir> <out_dir>   (resumable)"""
import sys, torch
from rnn_lib import run_experiments
torch.set_num_threads(2)
v, d, o = sys.argv[1:4]
run_experiments(v, d, o, log=lambda m: print(m, flush=True))
