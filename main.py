"""Experimental pipeline for baseline vs incremental class learning.

The script trains and evaluates feed-forward neural networks on the
UCI White Wine Quality dataset under class imbalance.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, f1_score
from collections import Counter
import random
import os
import copy

class Z:
    """Central configuration container used by baseline and incremental runs."""
    durl ="https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"
    sds =[42,123,456,789,101]
    rsd =42
    tsz =0.2
    vsz =0.2
    lrt =0.001
    drt =0.2
    bod ="results_baseline"
    beps =1000
    barch ={
        "1_layer_100": [100],
        "1_layer_500": [500],
        "1_layer_1000": [1000],
        "2_layers_100": [100, 100],
        "2_layers_500": [500, 500],
        "2_layers_1000": [1000, 1000],
        "3_layers_100": [100, 100, 100],
        "3_layers_500": [500, 500, 500],
    }
    iod ="results_incremental"
    istr ="direct"
    icls =2
    ihls =[]
    epgs =100
    esp =20
    mgs =50
    nis =50
    gp =15
    gm ='loss'

class M(nn.Module):
    """Dynamically growable MLP with expandable output layer and hidden width."""
    def __init__(self, a0, a1, a2, a3):
        super(M, self).__init__()
        self.a0 =a0
        self.a1 =list(a1) if a1 else []
        self.a2 =a2
        self.a3 =a3
        self.bld()

    def bld(self):
        l =[]
        p =self.a0
        if self.a1:
            for s in self.a1:
                l.append(nn.Linear(p, s))
                l.append(nn.ReLU())
                l.append(nn.Dropout(self.a3))
                p =s
        self.h =nn.Sequential(*l)
        self.o =nn.Linear(p, self.a2)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.o(self.h(x))

    def addout(self):
        old =self.o
        nnn =self.a2 + 1
        prev =self.a1[-1] if self.a1 else self.a0
        new =nn.Linear(prev, nnn)
        nn.init.kaiming_normal_(new.weight, mode='fan_in', nonlinearity='relu')
        if new.bias is not None:
            nn.init.constant_(new.bias, 0)
        with torch.no_grad():
            new.weight[:self.a2, :] =old.weight.data
            new.bias[:self.a2] =old.bias.data
        self.o =new
        self.a2 =nnn

    def grw(self, inc):
        old =copy.deepcopy(self.state_dict())
        if not self.a1 :
            self.a1 =[inc]
        else:
            self.a1 =[x + inc for x in self.a1]
        self.bld()
        ns =self.state_dict()
        for k, v in old.items():
            if k in ns and ns[k].shape ==v.shape:
                ns[k].copy_(v)
            elif k in ns:
                if 'weight' in k:
                    od, id =v.shape
                    ns[k][:od, :id].copy_(v)
                elif 'bias' in k:
                    od =v.shape[0]
                    ns[k][:od].copy_(v)
        self.load_state_dict(ns)

class X:
    """Baseline experiment runner (all classes available from the start)."""
    def __init__(self, cfg):
        self.c =cfg
        self.d =torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed()
        self.out =os.path.join(self.c.bod, self.c.istr, f"seed_{self.c.rsd}")
        os.makedirs(self.out, exist_ok=True)
        self.T ={}
        self.i =0
        self.n =0

    def seed(self):
        random.seed(self.c.rsd)
        np.random.seed(self.c.rsd)
        torch.manual_seed(self.c.rsd)

    def ldpr(self):
        df =pd.read_csv(self.c.durl, delimiter=';')
        Xf =df.drop('quality', axis=1)
        y =df['quality']
        self.n =len(y.unique())
        self.i =Xf.shape[1]
        a1, a2, b1, b2 =train_test_split(Xf, y, test_size=self.c.tsz, random_state=self.c.rsd, stratify=y)
        A1, A2, B1, B2 =train_test_split(a1, b1, test_size=self.c.vsz, random_state=self.c.rsd, stratify=b1)
        sc =StandardScaler().fit(A1)
        self.T['xtr'] =torch.tensor(sc.transform(A1), dtype=torch.float32).to(self.d)
        self.T['ytr'] =torch.tensor(B1.values, dtype=torch.long).to(self.d)
        self.T['xv'] =torch.tensor(sc.transform(A2), dtype=torch.float32).to(self.d)
        self.T['yv'] =torch.tensor(B2.values, dtype=torch.long).to(self.d)
        self.T['xt'] =torch.tensor(sc.transform(a2), dtype=torch.float32).to(self.d)
        self.T['yt'] =torch.tensor(b2.values, dtype=torch.long).to(self.d)
        self.lm ={o: n for n, o in enumerate(sorted(y.unique()))}
        self.rm ={v: k for k, v in self.lm.items()}
        for s in ['ytr', 'yv', 'yt']:
            self.T[s] =torch.tensor([self.lm[l] for l in self.T[s].tolist()], dtype=torch.long).to(self.d)

    def runx(self):
        self.ldpr()
        h ={}
        r ={}
        for nm, hls in self.c.barch.items():
            m =M(self.i, hls, self.n, self.c.drt).to(self.d)
            cr =nn.CrossEntropyLoss()
            op =optim.Adam(m.parameters(), lr=self.c.lrt)
            tL, vL =[], []
            bvf =-1.0
            bvl =float('inf')
            be =-1
            bs =None
            for e in range(self.c.beps):
                m.train()
                out =m(self.T['xtr'])
                lo =cr(out, self.T['ytr'])
                op.zero_grad()
                lo.backward()
                op.step()
                tL.append(lo.item())
                m.eval()
                with torch.no_grad():
                    vo =m(self.T['xv'])
                    vl =cr(vo, self.T['yv']).item()
                    vL.append(vl)
                    if self.c.istr =='sophisticated':
                        _, vp =torch.max(vo, 1)
                        vf =f1_score(self.T['yv'].cpu(), vp.cpu(), average='macro', zero_division=0)
                        if vf > bvf:
                            bvf =vf
                            be =e
                            bs =copy.deepcopy(m.state_dict())
                    else:
                        if vl < bvl:
                            bvl =vl
                            be =e
                            bs =copy.deepcopy(m.state_dict())
            h[nm] ={'train': tL, 'val': vL, 'best_epoch': be}
            if bs:
                m.load_state_dict(bs)
            m.eval()
            with torch.no_grad():
                out =m(self.T['xt'])
                _, pr =torch.max(out.data, 1)
                yto =[self.rm[l] for l in self.T['yt'].tolist()]
                pom =[self.rm[l] for l in pr.tolist()]
                tns =[str(self.rm[i]) for i in range(self.n)]
                rd =classification_report(yto, pom, target_names=tns, zero_division=0, output_dict=True)
                rs =classification_report(yto, pom, target_names=tns, zero_division=0)
                f1m =rd['macro avg']['f1-score']
                r[nm] ={'report_dict': rd, 'report_str': rs, 'f1_macro': f1m}
        self.plcrv(h)
        return r

    def plcrv(self, H):
        nnn =len(H)
        c =3
        r =(nnn + c - 1) // c
        plt.figure(figsize=(8 * c, 6 * r))
        for i, (n, d) in enumerate(H.items()):
            ax =plt.subplot(r, c, i + 1)
            ax.plot(d['train'], label='Training Loss')
            ax.plot(d['val'], label='Validation Loss')
            be =d.get('best_epoch')
            if be is not None:
                ax.axvline(x=be, color='g', linestyle='--', linewidth=2)
            ax.set_title(n, fontsize=24)
            ax.set_xlabel('Epochs', fontsize=22)
            ax.set_ylabel('Loss', fontsize=22)
            ax.legend(fontsize=22)
            ax.grid(True)
        plt.tight_layout()
        fn =f"{self.c.istr}_baseline_{self.c.rsd}_learning_curves.png"
        fp =os.path.join(self.out, fn)
        plt.savefig(fp)
        plt.close()

class Y:
    """Incremental experiment runner (classes introduced phase by phase)."""
    def __init__(self, cfg):
        self.c =cfg
        self.d =torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed()
        self.out =os.path.join(self.c.iod, self.c.istr, f"seed_{self.c.rsd}")
        os.makedirs(self.out, exist_ok=True)
        self.F ={}
        self.L =[]
        self.A =[]
        self.ord =None

    def det(self):
        cc =Counter(self.F['y_train'])
        o =sorted(cc.keys(), key=lambda x: cc[x])
        return o

    def seed(self):
        random.seed(self.c.rsd)
        np.random.seed(self.c.rsd)
        torch.manual_seed(self.c.rsd)

    def ldpr(self):
        df =pd.read_csv(self.c.durl, delimiter=';')
        Xf =df.drop('quality', axis=1)
        y =df['quality']
        a1, a2, b1, b2 =train_test_split(Xf, y, test_size=self.c.tsz, random_state=self.c.rsd, stratify=y)
        A1, A2, B1, B2 =train_test_split(a1, b1, test_size=self.c.vsz, random_state=self.c.rsd, stratify=b1)
        sc =StandardScaler().fit(A1)
        self.F['X_train'] =pd.DataFrame(sc.transform(A1), index=B1.index, columns=Xf.columns)
        self.F['y_train'] =B1
        self.F['X_val'] =pd.DataFrame(sc.transform(A2), index=B2.index, columns=Xf.columns)
        self.F['y_val'] =B2
        self.F['X_test'] =pd.DataFrame(sc.transform(a2), index=b2.index, columns=Xf.columns)
        self.F['y_test'] =b2
        self.i =Xf.shape[1]

    def sub(self, active):
        s ={}
        lm ={o: n for n, o in enumerate(active)}
        for p in ['train', 'val', 'test']:
            Xf, yf =self.F[f'X_{p}'], self.F[f'y_{p}']
            m =yf.isin(active)
            Xs, ys =Xf[m], yf[m]
            yr =ys.map(lm)
            s[f'X_{p}'] =torch.tensor(Xs.values, dtype=torch.float32).to(self.d)
            s[f'y_{p}'] =torch.tensor(yr.values, dtype=torch.long).to(self.d)
        return s

    def phs(self, mdl, active, pnum):
        lg =[]
        bf1 =-1.0
        bl =float('inf')
        bestm =None
        pat =0
        for a in range(self.c.mgs):
            opt =optim.Adam(mdl.parameters(), lr=self.c.LEARNING_RATE)
            cr =nn.CrossEntropyLoss()
            ds =self.sub(active)
            Xtr, ytr, Xv, yv =ds['X_train'], ds['y_train'], ds['X_val'], ds['y_val']
            trl, vl =[], []
            bes =float('inf')
            no =0
            bfst =-1.0
            bst =None
            for e in range(self.c.epgs):
                mdl.train()
                opt.zero_grad()
                los =cr(mdl(Xtr), ytr)
                los.backward()
                opt.step()
                trl.append(los.item())
                mdl.eval()
                with torch.no_grad():
                    vout =mdl(Xv)
                    v_l =cr(vout, yv).item()
                    vl.append(v_l)
                    if v_l < bes:
                        bes =v_l
                        no =0
                    else:
                        no +=1
                    _, vp =torch.max(vout, 1)
                    curf =f1_score(yv.cpu(), vp.cpu(), average='macro', zero_division=0)
                    if curf > bfst:
                        bfst =curf
                        bst =copy.deepcopy(mdl.state_dict())
                if no >=self.c.esp:
                    break
            if bst:
                mdl.load_state_dict(bst)
            mdl.eval()
            with torch.no_grad():
                _, vp =torch.max(mdl(self.sub(active)['X_val']), 1)
                cur_val_f1 =f1_score(self.sub(active)['y_val'].cpu(), vp.cpu(), average='macro', zero_division=0)
                _, tp =torch.max(mdl(self.sub(active)['X_train']), 1)
                cur_tr_f1 =f1_score(self.sub(active)['y_train'].cpu(), tp.cpu(), average='macro', zero_division=0)
            cur_vl =np.mean(vl[-self.c.esp:]) if vl else float('inf')
            cur_trl =np.mean(trl[-self.c.esp:]) if trl else float('inf')
            total_n =sum(mdl.a1)
            lg.append({"total_neurons": total_n, "train_loss": cur_trl, "val_loss": cur_vl, "train_f1": cur_tr_f1, "val_f1": cur_val_f1})
            if self.c.INCREMENTAL_STRATEGY =='sophisticated':
                if cur_val_f1 > bf1:
                    bf1 =cur_val_f1
                    bestm =copy.deepcopy(mdl)
                if cur_vl < bl:
                    bl =cur_vl
                    pat =0
                else:
                    pat +=1
            elif self.c.INCREMENTAL_STRATEGY =='direct':
                if cur_vl < bl:
                    bl =cur_vl
                    bestm =copy.deepcopy(mdl)
                    pat =0
                else:
                    pat +=1
            else:
                raise ValueError(f"Unknown incremental strategy: {self.c.INCREMENTAL_STRATEGY}")
            if pat >=self.c.gp:
                break
            mdl.grw(self.c.nis)
            mdl =mdl.to(self.d)
        self.A.append({"phase_num": pnum, "log": lg, "best_arch": bestm.a1 if bestm else [], "classes": list(active)})
        if bestm is None:
            return mdl
        return bestm

    def genr(self):
        if not self.L:
            return


    def heur(self, ax, log, best_arch, pnum, classes):
        if not log:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center')
            ax.set_title(f'Phase {pnum} (Classes: {classes})', fontsize=24)
            return
        df =pd.DataFrame(log)
        c1 ='tab:red'
        ax.set_xlabel('Total Number of Hidden Neurons', fontsize=22)
        ax.set_ylabel('Loss', color=c1, fontsize=22)
        ax.plot(df['total_neurons'], df['train_loss'], color=c1, linestyle='--', marker='.', label='Training Loss')
        ax.plot(df['total_neurons'], df['val_loss'], color=c1, linestyle='-', marker='o', label='Validation Loss')
        ax.tick_params(axis='y', labelcolor=c1)
        ax2 =ax.twinx()
        c2 ='tab:blue'
        ax2.set_ylabel('F1 Macro Score', color=c2, fontsize=22)
        ax2.plot(df['total_neurons'], df['train_f1'], color=c2, linestyle='--', marker='.', label='Training F1')
        ax2.plot(df['total_neurons'], df['val_f1'], color=c2, linestyle='-', marker='o', label='Validation F1')
        ax2.tick_params(axis='y', labelcolor=c2)
        if best_arch is not None:
            cn =sum(best_arch)
            ax.axvline(x=cn, color='g', linestyle='--', linewidth=2)
        l1, la1 =ax.get_legend_handles_labels()
        l2, la2 =ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, la1 + la2, loc='upper center', bbox_to_anchor=(0.5, 1.3), ncol=3, fontsize=22)
        ax.grid(True)
        ax.set_title(f'Phase {pnum} (Classes: {classes})', fontsize=24)

    def allp(self):
        if not self.A:
            return
        n =len(self.A)
        cols =2
        rows =(n + cols - 1) // cols
        fig, axes =plt.subplots(rows, cols, figsize=(12 * cols, 8 * rows), squeeze=False)
        axes =axes.flatten()
        for i, p in enumerate(self.A):
            self.heur(axes[i], p['log'], p['best_arch'], p['phase_num'], p['classes'])
        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])
        fig.tight_layout(rect=[0, 0.03, 1, 0.97])
        fn =f"{self.c.INCREMENTAL_STRATEGY}_incremental_{self.c.RANDOM_SEED}_phase_heuristics.png"
        fp =os.path.join(self.out, fn)
        plt.savefig(fp)
        plt.close()

    def f1p(self):
        if not self.L:
            return
        df =pd.DataFrame(self.L)
        df['class_labels'] =df['classes'].apply(lambda x: str(sorted(x)))
        plt.figure(figsize=(12, 7))
        plt.plot(df['class_labels'], df['f1_macro'], marker='o', linestyle='-')
        plt.xlabel('Active Classes', fontsize=22)
        plt.ylabel('F1 Macro Score', fontsize=22)
        plt.xticks(rotation=45, ha='right', fontsize=18); plt.grid(True); plt.tight_layout()
        fn =f"{self.c.INCREMENTAL_STRATEGY}_incremental_{self.c.RANDOM_SEED}_f1_vs_classes.png"
        fp =os.path.join(self.out, fn)
        plt.savefig(fp); plt.close()

    def runx(self):
        self.ldpr()
        self.ord =self.det()
        mdl =M(self.i, self.c.ihls, num_classes=0, a3=self.c.drt).to(self.d)
        active =[]
        init =self.ord[:2]
        rem =self.ord[2:]
        active.extend(init)
        active.sort()
        mdl.addout()
        mdl.addout()
        mdl =mdl.to(self.d)
        mdl =self.phs(mdl, active, pnum=1)
        self.evalp(mdl, active, pnum=1)
        for ii, cc in enumerate(rem):
            pn =ii + 2
            active.append(cc)
            active.sort()
            mdl.addout()
            mdl =mdl.to(self.d)
            mdl =self.phs(mdl, active, pnum=pn)
            self.evalp(mdl, active, pnum=pn)
        self.genr()
        self.f1p()
        self.allp()
        return self.L

def gs(all_runs):
    """Aggregate per-run macro-F1 scores by model name."""
    a ={}
    for r in all_runs:
        for n, res in r.items():
            a.setdefault(n, []).append(res['f1_macro'])
    df =pd.DataFrame.from_dict(a, orient='index')
    m =df.mean(axis=1)
    s =df.std(axis=1)
    rep =pd.DataFrame({'Mean Test F1': m, 'Std Dev (Test F1)': s})
    return rep.sort_values(by='Mean Test F1', ascending=False)

def sumbas(all_baseline_results, cfg):
    """Baseline summary hook (kept for compatibility with existing workflow)."""
    st =gs(all_baseline_results)
    sd =os.path.join(cfg.bod, cfg.istr)
    os.makedirs(sd, exist_ok=True)


def sumincr(all_incremental_results, cfg):
    """Incremental summary hook (kept for compatibility with existing workflow)."""
    a ={}
    for run in all_incremental_results:
        for ph in run:
            p =ph['phase']
            a.setdefault(p, {'macro_avg': []})
            a[p]['macro_avg'].append(ph['f1_macro'])
            rd =ph['report_dict']
            for k, m in rd.items():
                if k.isdigit():
                    a[p].setdefault(k, []).append(m['f1-score'])
    def ms_str(scores):
        return f"{np.mean(scores):.3f} ± {np.std(scores):.3f}"

def compp(all_baseline_results, all_incremental_results, cfg):
    """Compute final baseline vs incremental comparison statistics."""
    bs =gs(all_baseline_results)
    best =bs.index[0]
    bm =bs.iloc[0]['Mean Test F1']
    bsdev =bs.iloc[0]['Std Dev (Test F1)']
    thr =bm - bsdev
    tp =bs[bs['Mean Test F1'] >=thr]
    tp['complexity'] =[sum(cfg.barch[name]) for name in tp.index]
    final =tp.sort_values(by='complexity').index[0]
    baseline_f1s =[run[final]['f1_macro'] for run in all_baseline_results]
    incremental_f1s =[run[-1]['f1_macro'] for run in all_incremental_results]
    from scipy.stats import ttest_rel
    t_stat, p_value =ttest_rel(baseline_f1s, incremental_f1s)
    first =all_baseline_results[0][final]['report_dict']
    class_labels =[k for k in first.keys() if k.isdigit()]
    base_cls ={c: [] for c in class_labels}
    incr_cls ={c: [] for c in class_labels}
    for run in all_baseline_results:
        rep =run[final]['report_dict']
        for c in class_labels:
            base_cls[c].append(rep.get(c, {}).get('f1-score', 0))
    for run in all_incremental_results:
        rep =run[-1]['report_dict']
        for c in class_labels:
            incr_cls[c].append(rep.get(c, {}).get('f1-score', 0))
    def ms(scores):
        return f"{np.mean(scores):.3f} ± {np.std(scores):.3f}"
    compd ={"Class": class_labels, "Baseline Test F1 (Mean ± Std)": [ms(base_cls[c]) for c in class_labels], "Incremental Test F1 (Mean ± Std)": [ms(incr_cls[c]) for c in class_labels]}
    compd["Class"].append("MACRO AVG")
    compd["Baseline Test F1 (Mean ± Std)"].append(ms(baseline_f1s))
    compd["Incremental Test F1 (Mean ± Std)"].append(ms(incremental_f1s))
    dfc =pd.DataFrame(compd).set_index("Class")
    sd =os.path.join(cfg.bod, cfg.istr)


if __name__ =="__main__":
    cfg =Z()
    A =[]
    for s in cfg.sds:
        cfg.rsd =s
        ex =X(cfg)
        r =ex.runx()
        A.append(r)
    B =[]
    for s in cfg.sds:
        cfg.rsd =s
        ex =Y(cfg)
        r =ex.runx()
        B.append(r)
    if A and B:
        sumbas(A, cfg)
        sumincr(B, cfg)
        compp(A, B, cfg)
