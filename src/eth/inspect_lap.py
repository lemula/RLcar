"""Draw a vector inspection sheet for the worst audited lap, using recorded XY only."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from .audit import require, read
from .excursions import geometry, inputs, project

INK = '#152935'
BLUE = '#00688a'
RED = '#b93724'
GREEN = '#006b46'
GREY = '#62737f'


def plot(folder,metrics,out):
    record = json.loads((metrics/'metrics.json').read_text())
    audit = json.loads((folder/'audit.json').read_text())
    require(record['checkpoint_sha256']==audit['checkpoint_sha256'], 'Wrong checkpoint')
    peak = record['peak']
    trial, = [r for r in read(folder/'summary.csv') if r['case']==peak['case']]
    scope = '\u6574\u5708' if int(trial['finished']) else '\u7ec8\u6b62\u524d'
    actual, = folder.glob('????_'+peak['case']+'.csv')
    trace = inputs(actual)
    path = geometry(peak['scene'])
    project(path,trace)
    s,road = path
    time = trace['time_s']
    st = trace['station_m']
    e = trace['ey_m']
    xy = np.column_stack([trace['x_m'],trace['y_m']])
    i = int(np.argmax(abs(e)))
    require(abs(abs(e[i])-peak['peak_m'])<1e-6,'Wrong lap')
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,
                         'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':GREY,
                         'xtick.color':INK,'ytick.color':INK,'svg.fonttype':'path','pdf.fonttype':42})
    fig = plt.figure(figsize=(12.8,12),facecolor='white')
    fig.text(.075,.954,'\u5b66\u751f\u72ec\u7acb\u63a7\u5236 | \u6700\u5927\u6a2a\u5411\u504f\u5dee\u5de5\u51b5',fontsize=19,weight='bold')
    desc = (f"\u8f68\u8ff9 {peak['scene']}     |     {peak['speed']} km/h     |     \u53cc\u901a\u9053\u65f6\u5ef6 {peak['delay']}"
            f"     |     {scope} RMSE {peak['rmse_m']:.3f} m     |     \u5cf0\u503c {abs(e[i]):.3f} m"
            f"     |     \u91cc\u7a0b {st[i]:.1f} m")
    fig.text(.075,.925,desc,color='#3d5261',fontsize=11)
    overview = fig.add_axes([.087,.593,.365,.26])
    zoom = fig.add_axes([.554,.593,.366,.26])
    fig.text(.075,.88,'A   \u5168\u7a0b\u8f68\u8ff9',fontsize=12,weight='bold')
    fig.text(.54,.88,'B   \u6700\u5927\u504f\u5dee\u9644\u8fd1',fontsize=12,weight='bold')
    radius = max(13.,4.*abs(e[i]))
    center = xy[i]
    for ax in (overview,zoom):
        ax.plot(road[:,0],road[:,1],color=GREY,linestyle=(0,(3.,2.)),lw=1.4,label='\u53c2\u8003\u8f68\u8ff9',zorder=2)
        ax.plot(xy[:,0],xy[:,1],color=BLUE,lw=1.05,label='\u5b66\u751f\u8f68\u8ff9',zorder=3)
        ax.plot(*center,marker='o',color=RED,ms=6,mec='white',mew=.8,zorder=4)
        ax.set_aspect('equal',adjustable='box')
        ax.set_xlabel('X (m)',labelpad=2)
        ax.set_ylabel('Y (m)',labelpad=2)
        ax.grid(color='#dce3e8',lw=.6)
        ax.tick_params(length=3,labelsize=9)
    box=Rectangle(center-[1.36*radius,radius],2.72*radius,2*radius,fill=False,lw=1.25,edgecolor=RED,zorder=5)
    overview.add_patch(box)
    zoom.set_xlim(center[0]-1.36*radius,center[0]+1.36*radius)
    zoom.set_ylim(center[1]-radius,center[1]+radius)
    zoom.legend(loc='best',framealpha=.92,fontsize=9)
    loc = [np.interp(st[i],s,a) for a in road.T]
    zoom.plot([center[0],loc[0]],[center[1],loc[1]],lw=1.1,color=RED)
    zoom.scatter([loc[0]],[loc[1]],color=GREY,s=17,zorder=4)
    half = 10.
    axes = [fig.add_axes([.106,y,.823,.102]) for y in (.397,.246,.095)]
    for j,ax in enumerate(axes):
        ax.set_xlim(max(0.,time[i]-half),min(time[-1]+.18,time[i]+half))
        ax.grid(color='#dce3e8',lw=.6)
        ax.axvline(time[i],lw=.85,color=RED,ls=(0,(3,2)),alpha=.9)
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.tick_params(labelsize=9,length=3)
        if j<2:
            ax.tick_params(labelbottom=False)
    ax=axes[0]
    ax.plot(time,e,color=BLUE,lw=1.15)
    ax.axhline(0,color=GREY,lw=.65)
    ax.fill_between(time,-.5,.5,color='#eaf4eb',zorder=-1)
    ax.plot(time[i],e[i],'o',color=RED,ms=6,mec='white',mew=.8)
    ax.set_ylim(-max(.8,abs(e[i])*1.25),max(.8,abs(e[i])*1.25))
    ax.set_title('C   \u6a2a\u5411\u8bef\u5dee',loc='left',pad=7,weight='bold',fontsize=11)
    ax.set_ylabel('\u8bef\u5dee (m)')
    ax.text(.998,1.065,'\u6d45\u7eff\u8272\u5e26\u4e3a \u00b10.5 m\uff0c\u7ea2\u8272\u865a\u7ebf\u4e3a\u5cf0\u503c\u65f6\u523b',transform=ax.transAxes,
            color=GREY,fontsize=9,ha='right')
    ax=axes[1]
    ax.plot(time,trace['sent_deg'],lw=1.,color=BLUE,label='\u53d1\u9001\u89d2')
    ax.plot(time,trace['applied_deg'],lw=1.,color=RED,label='\u5ef6\u8fdf\u5230\u8fbe\u89d2')
    ax.set_ylabel('\u524d\u8f6e\u8f6c\u89d2 (\u00b0)')
    ax.set_title('D   \u63a7\u5236\u6307\u4ee4',loc='left',pad=7,weight='bold',fontsize=11)
    ax=axes[2]
    ax.step(time,trace['sensor_delay'],where='post',lw=1.,color=GREEN,label='\u4f20\u611f\u5668')
    ax.step(time,trace['actuator_delay'],where='post',lw=1.,color=RED,label='\u6267\u884c\u5668')
    ax.set_title('E   \u5b9e\u9645\u751f\u6548\u65f6\u5ef6',loc='left',pad=7,weight='bold',fontsize=11)
    ax.set_ylim(-.6,15.6)
    ax.set_yticks([0,3,6,9,12,15])
    ax.set_ylabel('\u65f6\u5ef6 (\u6b65)')
    ax.set_xlabel('\u4eff\u771f\u65f6\u95f4 (s)')
    for ax in axes[1:]:
        ax.legend(ncol=2,loc='lower right',bbox_to_anchor=(1.01,1.),frameon=False,fontsize=9)
    fig.text(.075,.027,'\u8f66\u8f86\u4f4d\u7f6e\u4e3a CarSim Xo / Yo\uff0c\u53c2\u8003\u8f68\u8ff9\u5bf9\u9f50\u5230\u4eff\u771f\u8d77\u70b9\u3002\u6bcf\u6b65 0.05 s\u3002',fontsize=9,color=GREY)
    fig.text(.93,.027,'SHA256: '+audit['checkpoint_sha256'][:16],fontsize=9,color=GREY,ha='right')
    for ext in ['svg','png']:
        fig.savefig(out/('worst_case.'+ext),dpi=125)
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('metrics',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    plot(a.folder,a.metrics,a.output or a.metrics)
