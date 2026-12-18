import sys, time, argparse
from pathlib import Path
import pandas as pd
import numpy as np
import torch
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root))
from inference import Detector,load_manifest
from team_models.recurrent import tokenize_lstm_raw
from team_models.rnn_lib import collate
torch.set_num_threads(4)
parser=argparse.ArgumentParser()
parser.add_argument("--data-dir",type=Path,required=True)
parser.add_argument("--output-dir",type=Path,required=True)
parser.add_argument("--variant",choices=["raw","preprocessed","both"],default="both")
args=parser.parse_args()
src=args.data_dir
out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
for v in (("raw","preprocessed") if args.variant=="both" else (args.variant,)):
    cfg=next(x for x in load_manifest() if x['id']==f'lstm_{v}')
    m=Detector(cfg).team
    df=pd.read_csv(src/f"test_{v}.csv",dtype={'question_id':str},keep_default_na=False)
    texts=df[v+'_text'].astype(str)
    ids=[[m.vocab.get(t,1) for t in (tokenize_lstm_raw(s) if v=="raw" else s.split())[:m.max_len]] or [1] for s in texts]
    order=list(range(len(ids))); probs=np.zeros(len(ids),dtype=np.float64)
    t=time.perf_counter()
    with torch.inference_mode():
        for i in range(0,len(order),64):
            ix=order[i:i+64]
            x,l=collate([ids[j] for j in ix],"cpu")
            probs[ix]=torch.sigmoid(m.model(x,l)).numpy()
            if i%2048==0: print(v,i,"/",len(order),flush=True)
    df["ai_probability"]=probs; df["predicted_label"]=(probs>=.5).astype(int)
    df.to_csv(out/f"lstm_{v}_selected_predictions.csv",index=False)
    y=df.label.to_numpy(); pr=df.predicted_label.to_numpy()
    print(v,"acc",(y==pr).mean(),"tn",((y==0)&(pr==0)).sum(),"fp",((y==0)&(pr==1)).sum(),"fn",((y==1)&(pr==0)).sum(),"tp",((y==1)&(pr==1)).sum(),"CPU ms/text",1000*(time.perf_counter()-t)/len(y),flush=True)
