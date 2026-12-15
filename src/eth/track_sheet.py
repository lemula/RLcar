"""Seven audited CarSim routes at one delay range, both speeds against station."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from .audit import read, require
from .cli import digest
from .excursions import geometry, inputs, project
from .inspect_lap import INK, BLUE, GREEN, GREY
from .report import DELAY_NAMES


def traces(folder,delay):
    audit = json.loads((folder/'audit.json').read_text())
    require(audit['summary_sha256']==digest(folder/'summary.csv')
            and audit['manifest_sha256']==digest(folder/'manifest.json')
            and audit['min_checked_state_columns']==14, 'Needs an audited evaluation')
    rows = read(folder/'summary.csv')
    pairs = {}
    for i,row in enumerate(rows):
        if int(row['delay'])!=delay:
            continue
        key = int(row['scene']),int(row['speed'])
        require(key not in pairs and row['reason']=='finish','Expect one finished trial per case')
        pairs[key] = row,inputs(folder/f"{i:04d}_{row['case']}.csv")
    require(set(pairs)=={(s,v) for s in range(1,8) for v in (25,36)},'Missing route or speed')
    require(len({d[0]['seed'] for d in pairs.values()})==1,'Use matched base seeds')
    return audit,pairs


def draw(folder,delay,out):
    audit,pairs=traces(folder,delay)
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':9,
                         'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':GREY,
                         'xtick.color':INK,'ytick.color':INK,'svg.fonttype':'path',
                         'path.simplify':False})
    fig=plt.figure(figsize=(13,18.8),facecolor='white')
    fig.text(.058,.964,'\u65f6\u5ef6\u4e0b\u7684\u8f68\u8ff9\u8ddf\u8e2a  |  \u5b66\u751f\u72ec\u7acb\u63a7\u5236',size=18,weight='bold')
    desc=(f"CarSim C-Class     /     \u53cc\u901a\u9053\u65f6\u5ef6 {DELAY_NAMES[delay]} \u6b65     /     \u91c7\u6837 50 ms"
          f"     /     \u4f20\u611f\u5668\u79cd\u5b50 {pairs[1,25][0]['seed']}")
    fig.text(.058,.942,desc,color=GREY,size=10)
    labels=[('\u53c2\u8003\u8f68\u8ff9',GREY,'--'),('25 km/h',GREEN,'-'),('36 km/h',BLUE,'-')]
    handles=[Line2D([],[],lw=1.2,ls=style,color=c,label=t) for t,c,style in labels]
    fig.legend(handles=handles,ncol=3,frameon=False,loc='upper right',bbox_to_anchor=(.962,.97))
    fig.text(.059,.915,'A   \u8f66\u8f86\u4f4d\u7f6e  X\u3001Y (m)',weight='bold',size=11)
    fig.text(.442,.915,'B   \u6a2a\u5411\u8bef\u5dee (m) \u4e0e\u53c2\u8003\u91cc\u7a0b (km)',weight='bold',size=11)
    fig.text(.954,.915,'\u5706\u70b9\u6807\u51fa\u5404\u81ea\u7edd\u5bf9\u8bef\u5dee\u6700\u5927\u5904',ha='right',color=GREY)
    for scene in range(1,8):
        y=.81-.122*(scene-1)
        route=geometry(scene)
        s,xy=route
        ax=fig.add_axes([.108,y,.261,.077])
        err=fig.add_axes([.442,y,.512,.077])
        ax.plot(*xy.T,color=GREY,ls=(0,(3,2)),lw=1.3)
        caption=[]
        peak=0.
        for speed,c in [(25,GREEN),(36,BLUE)]:
            row,data=pairs[scene,speed]
            project(route,data)
            station=data['station_m']/1000.
            e=data['ey_m']
            i=int(np.argmax(abs(e)))
            value=abs(e[i])
            rms=np.sqrt(np.mean(e**2))
            require(len(e)==int(row['steps']) and abs(value-float(row['peak']))<1.e-6
                    and abs(rms-float(row['rmse']))<1.e-6,'Trace mismatch')
            caption.append(f'{speed} km/h:  {rms:.3f} / {value:.2f}')
            peak=max(peak,value)
            pos=np.column_stack((data['x_m'],data['y_m']))
            ax.plot(*pos.T,color=c,lw=.82 if speed==25 else .6)
            err.plot(station,e,color=c,lw=.58)
            for target,x0,y0 in [(ax,*pos[i]),(err,station[i],e[i])]:
                target.plot(x0,y0,'o',ms=4.4,color=c,mec='white',mew=.6,zorder=4)
        if scene>2:
            ax.set_aspect('equal',adjustable='datalim')
        fig.text(.058,y+.084,f'\u8f68\u8ff9 {scene}   /   {s[-1]/1000.:.3f} km',weight='bold')
        fig.text(.442,y+.084,'RMSE / \u5cf0\u503c (m)      '+ '        |        '.join(caption),color=INK)
        bound=max(.2,1.14*peak)
        err.set_ylim(-bound,bound)
        err.set_xlim(0.,s[-1]/1000.)
        err.axhline(0.,lw=.6,color=GREY,zorder=0)
        for a in [ax,err]:
            a.yaxis.set_major_locator(MaxNLocator(nbins=4,prune='both'))
            a.xaxis.set_major_locator(MaxNLocator(nbins=5 if a is ax else 8))
            a.grid(color='#dce3e8',lw=.45)
            a.spines[['top','right']].set_visible(False)
            a.tick_params(length=2,labelsize=8)
    fig.text(.058,.026,'\u4f4d\u7f6e\u91c7\u7528 CarSim Xo / Yo\uff0c\u53c2\u8003\u7ebf\u5bf9\u9f50\u4eff\u771f\u8d77\u70b9\u3002\u8f68\u8ff9 1\u30012 \u7684\u7eb5\u8f74\u72ec\u7acb\u7f29\u653e\u3002\u5404\u884c\u6309\u5b9e\u9645\u8bef\u5dee\u8bbe\u5b9a\u7eb5\u8f74\u3002',color=GREY)
    fig.text(.954,.026,'SHA256: '+audit['checkpoint_sha256'][:16],ha='right',color=GREY)
    for ext in ['png','svg']:
        fig.savefig(out/('routes_'+str(delay)+'.'+ext),dpi=115)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--delay',type=int,default=5,choices=range(6))
    args=p.parse_args()
    draw(args.folder,args.delay,args.output)
