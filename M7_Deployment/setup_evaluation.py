"""Rebuild M6 comparison using the actual deployed LSTM checkpoint predictions."""
import argparse, shutil
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p=argparse.ArgumentParser()
p.add_argument("--m6-dir",type=Path,required=True)
p.add_argument("--predictions-dir",type=Path,required=True)
a=p.parse_args()
root=Path(__file__).resolve().parent
out=root/"evaluation"; out.mkdir(exist_ok=True)
fig=root/"figures"
raw=pd.read_csv(a.predictions_dir/"lstm_raw_selected_predictions.csv")
groups=pd.qcut(raw.raw_text.str.split().str.len(),3,labels=["short","medium","long"])
comp=pd.read_csv(a.m6_dir/"comparison_all.csv")
shutil.copy2(a.m6_dir/"comparison_all.csv",out/"original_m6_comparison_with_lstm_mismatch.csv")
topic=pd.read_csv(a.m6_dir/"accuracy_by_topic.csv",index_col=0)
length=pd.read_csv(a.m6_dir/"accuracy_by_length.csv",index_col=0)
fpfn=pd.read_csv(a.m6_dir/"fp_fn_counts.csv",index_col=0)
comp["metric_source"]="M6 supplied"
comp["timing_source"]="Original team-reported evaluation; heterogeneous hardware/batching"
for v in ["raw","preprocessed"]:
    pred=pd.read_csv(a.predictions_dir/f"lstm_{v}_selected_predictions.csv")
    assert len(pred)==9643 and pred[["question_id","label"]].equals(raw[["question_id","label"]])
    y=pred.label; q=pred.predicted_label
    tn=int(((y==0)&(q==0)).sum()); fp=int(((y==0)&(q==1)).sum())
    fn=int(((y==1)&(q==0)).sum()); tp=int(((y==1)&(q==1)).sum())
    mask=(comp.model=="LSTM")&(comp.variant==v)
    for key,value in dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tn+tp)/len(y),precision=tp/(tp+fp),recall=tp/(tp+fn),specificity=tn/(tn+fp),f1=2*tp/(2*tp+fp+fn)).items():comp.loc[mask,key]=value
    comp.loc[mask,"metric_source"]="M7 rerun: actual deployed baseline checkpoint, CPU, threshold 0.5"
    comp.loc[mask,"timing_source"]="M3 baseline reported evaluation time (not the M7 rerun)"
    name="LSTM-"+v
    topic[name]=(y==q).groupby(raw.source).mean().reindex(topic.index)
    length[name]=(y==q).groupby(groups,observed=True).mean().reindex(length.index)
    fpfn.loc[name]=[fp,fn]
    pred[["question_id","source","label","predicted_label","ai_probability"]].to_csv(out/f"lstm_{v}_selected_predictions.csv",index=False)
comp.to_csv(out/"comparison_all.csv",index=False)
comp["threshold"]=.5
comp["inference_ms"]=comp.ms_per_sample
comp[["model","variant","threshold","accuracy","precision","recall","specificity","f1","inference_ms"]].to_csv(root/"comparison.csv",index=False)
for name,df in [("accuracy_by_topic",topic),("accuracy_by_length",length),("fp_fn_counts",fpfn)]:df.to_csv(out/(name+".csv"))
for name in ["all_experiments.csv","transformer_experiments.csv","errors_best_model.csv"]:shutil.copy2(a.m6_dir/name,out/name)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
def save(f,name):
    f.tight_layout();f.savefig(fig/name,dpi=150,bbox_inches="tight",facecolor="white");plt.close(f)
f,ax=plt.subplots(figsize=(9,4.5))
comp.set_index("name")[["accuracy","f1"]].mul(100).plot.bar(ax=ax,color=["#2456a6","#11998e"])
ax.set_ylabel("Score (%)");ax.set_ylim(0,105);ax.set_xlabel("");ax.set_title("Test accuracy and F1 | 9,643 texts");ax.tick_params(axis="x",rotation=35);ax.grid(axis="y",alpha=.2)
save(f,"m6_test_metrics.png")
f,axs=plt.subplots(2,4,figsize=(12,6))
for ax,(_,r) in zip(axs.flat,comp.iterrows()):
    cm=np.array([[r.tn,r.fp],[r.fn,r.tp]],dtype=int)
    ax.imshow(cm,cmap="Blues",vmin=0,vmax=4865)
    for (i,j),value in np.ndenumerate(cm):ax.text(j,i,str(value),ha="center",va="center",color="white" if value>2400 else "#142336",weight="bold")
    ax.set_xticks([0,1],["Human","AI"]);ax.set_yticks([0,1],["Human","AI"]);ax.set_title(r["name"]);ax.set_xlabel("Predicted");ax.set_ylabel("Actual")
save(f,"m6_confusion_matrices.png")
for data,title,filename in [(topic,"Test accuracy by source (%)","m6_accuracy_by_topic.png"),(length,"Test accuracy by raw-text length tercile (%)","m6_accuracy_by_length.png")]:
    f,ax=plt.subplots(figsize=(11,4.7)); vals=data.T*100
    im=ax.imshow(vals,cmap="YlGnBu",vmin=60,vmax=100,aspect="auto")
    for (i,j),val in np.ndenumerate(vals.values):ax.text(j,i,f"{val:.1f}",ha="center",va="center",color="white" if val>=89 else "#142336",fontsize=9)
    ax.set_xticks(range(len(vals.columns)),vals.columns);ax.set_yticks(range(len(vals)),vals.index)
    ax.set_title(title);f.colorbar(im,ax=ax,label="%");save(f,filename)
print(comp[["name","accuracy","f1","tn","fp","fn","tp"]].to_string(index=False))
