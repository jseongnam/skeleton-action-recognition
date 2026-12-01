"""Train Cycle-TCN or the matched whole-video baseline on official split manifests."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score
from pose import normalize, proposals, resample


class Block(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        layers = []
        for c in (channels,128):
            layers.extend([nn.Conv1d(c,128,3,padding=dilation,dilation=dilation),
                           nn.BatchNorm1d(128),nn.ReLU(),nn.Dropout(.2)])
        self.convs = nn.Sequential(*layers)
        self.skip = nn.Identity() if channels==128 else nn.Conv1d(channels,128,1)

    def forward(self,x):
        return torch.relu(self.convs(x)+self.skip(x))


class TCN(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.encoder=nn.Sequential(Block(51,1),Block(128,2),Block(128,4))
        self.head=nn.Linear(128,k)

    def forward(self,x):
        return self.head(self.encoder(x.transpose(1,2)).mean(dim=2))


def pool(prob,meta,setting):
    mode,minimum,rule=setting
    idx=[i for i,(m,s,e) in enumerate(meta) if (mode=='all' or mode==m) and e-s>=minimum]
    p=prob[idx] if idx else prob
    confidence=p.max(axis=1)
    if rule=='vote':
        return np.bincount(p.argmax(axis=1),minlength=p.shape[1])/len(p)
    if rule=='confidence':
        return np.average(p,axis=0,weights=confidence)
    if rule=='entropy':
        weight=1+(p*np.log(p.clip(1e-12))).sum(axis=1)/np.log(p.shape[1])
        return np.average(p,axis=0,weights=weight.clip(1e-8))
    if rule.startswith('top'):
        p=p[np.argsort(-confidence,kind='stable')[:int(rule[3:])]]
    return p.mean(axis=0)


def scores(y,p,k):
    labels=np.arange(k)
    return dict(accuracy=accuracy_score(y,p),
                macro_f1=f1_score(y,p,labels=labels,average='macro',zero_division=0),
                observed_macro_f1=f1_score(y,p,labels=np.unique(y),average='macro',zero_division=0),
                weighted_f1=f1_score(y,p,labels=labels,average='weighted',zero_division=0))


def prepare_pose(raw_pose, method):
    pose = normalize(raw_pose)
    intervals = proposals(pose) if method == 'cycle' else [('video', 0, len(pose))]
    length = 32 if method == 'cycle' else 128
    tensor = np.stack([resample(pose[start:end], length) for _, start, end in intervals])
    return torch.from_numpy(tensor), intervals


def load_manifest(file,target,method):
    with file.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    groups={s:[] for s in ('train','val','test')}
    ids,paths=set(),set()
    mapping={}
    for r in rows:
        raw,canon=r['raw_label'],r['family']
        if mapping.setdefault(raw,canon)!=canon:
            raise ValueError(f'Inconsistent family for {raw}')
    names=sorted(set(mapping if target=='raw' else mapping.values()))
    for r in rows:
        path=(file.parent/r['pose']).resolve()
        vid=r['video_id']
        if vid in ids or path in paths:
            raise ValueError(f'Duplicate video or pose file: {vid}')
        ids.add(vid)
        paths.add(path)
        x, meta = prepare_pose(np.load(path, allow_pickle=False), method)
        label=r['raw_label' if target=='raw' else 'family']
        groups[r['split']].append((vid,x,meta,names.index(label)))
    if not all(groups.values()) or len(names)<2:
        raise ValueError('Need train, val and test videos and at least two classes')
    return groups,names,mapping


@torch.inference_mode()
def probabilities(net,records,device):
    net.eval()
    return [(torch.cat([net(part.to(device)).softmax(1).cpu() for part in x.split(256)]).numpy(),meta)
            for _,x,meta,_ in records]


def decisions(probs,setting):
    return [int(pool(p,m,setting).argmax()) for p,m in probs]


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(args.seed)
    groups,names,mapping=load_manifest(args.manifest,args.target,args.model)
    k=len(names)
    x=torch.cat([x for _,x,_,_ in groups['train']])
    y=torch.cat([torch.full((len(x),),i) for _,x,_,i in groups['train']])
    weight=torch.bincount(y,minlength=k).clamp(min=1).float().reciprocal().to(args.device)
    batches=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x,y),
                        batch_size=256 if args.model=='cycle' else 32,shuffle=True)
    net=TCN(k).to(args.device)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4)
    fixed=('all',0,'mean')
    val_y=[r[-1] for r in groups['val']]
    best=-1
    for epoch in range(args.epochs):
        net.train()
        for xb,yb in batches:
            opt.zero_grad()
            nn.functional.cross_entropy(net(xb.to(args.device)),yb.to(args.device),weight=weight).backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        probs=probabilities(net,groups['val'],args.device)
        val_score=scores(val_y,decisions(probs,fixed),k)['macro_f1']
        if val_score>best:
            best,best_epoch=val_score,epoch
            torch.save(net.state_dict(),args.out/'weights.pt')
        elif epoch-best_epoch>=15:
            break
    net.load_state_dict(torch.load(args.out/'weights.pt',weights_only=True,map_location=args.device))
    probs=probabilities(net,groups['val'],args.device)
    settings=itertools.product(('all','combined','arm','leg'),(0,5,10,15),
                               ('mean','vote','confidence','entropy','top1','top3','top5'))
    setting=max(settings,key=lambda s:scores(val_y,decisions(probs,s),k)['macro_f1']) if args.model=='cycle' else fixed
    probs=probabilities(net,groups['test'],args.device)
    pred=decisions(probs,setting)
    truth=[r[-1] for r in groups['test']]
    result=dict(classes=names,mapping=mapping,seed=args.seed,model=args.model,target=args.target,
                epoch=best_epoch+1,aggregation=setting,test=scores(truth,pred,k))
    if args.target=='raw':
        families=sorted(set(mapping.values()))
        indices=[families.index(mapping[n]) for n in names]
        result['post_hoc']=scores([indices[i] for i in truth],[indices[i] for i in pred],len(families))
    (args.out/'report.json').write_text(json.dumps(result,indent=2))
    with (args.out/'predictions.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['video_id','truth','prediction','cycles','full_video_fallback'])
        for (vid,_,meta,y),p in zip(groups['test'],pred):
            writer.writerow([vid,names[y],names[p],len(meta),meta[0][0]=='fallback'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--model',choices=['cycle','video'],default='cycle')
    parser.add_argument('--target',choices=['raw','direct'],default='direct')
    parser.add_argument('--seed',type=int,default=41)
    parser.add_argument('--epochs',type=int,choices=range(1,101),metavar='1..100',default=100)
    parser.add_argument('--device',default='cpu')
    run(parser.parse_args())
