"""Plot the audited one-seed 7 x 2 x 6 matrix as a vector figure."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .audit import read, require
from .report import DELAY_NAMES


def matrix(directory):
    rows = read(directory/'trials.csv')
    scores = json.loads((directory/'report.json').read_text())
    data = {(int(r['scene']),int(r['speed']),int(r['delay'])):r for r in rows}
    require(len(data)==len(rows)==84,'Use the primary one-seed report')
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'svg.fonttype':'path',
                         'axes.unicode_minus':False, 'pdf.fonttype':42})
    fig = plt.figure(figsize=(14.2,12.2),facecolor='white')
    fig.text(.067,.961,'\u5ef6\u8fdf\u89c2\u6d4b\u4e0b\u7684\u5b66\u751f\u7f51\u7edc\u72ec\u7acb\u95ed\u73af\u6d4b\u8bd5',fontsize=19,weight='bold',color='#172736')
    fig.text(.067,.93,f"CarSim C-Class     |     50 ms \u63a7\u5236\u5468\u671f     |     \u5b8c\u6210 {scores['all']['finished']}/84     |     \u8f68\u8ff9 7 \u4e3a\u7559\u51fa\u6d4b\u8bd5",color='#415662',fontsize=11)
    panels = [('rmse','\u6a2a\u5411\u8bef\u5dee RMSE (m)','#1d667d'),('peak','\u6700\u5927\u7edd\u5bf9\u6a2a\u5411\u8bef\u5dee (m)','#a73e22'),
              ('rms_increment','\u53d1\u9001\u8f6c\u89d2\u589e\u91cf RMS (\u00b0/\u6b65)','#336949')]
    for i,(key,name,tint) in enumerate(panels):
        ax=fig.add_axes([.095,.659-.292*i,.85,.186])
        a = [[data[(s,v,d)] for v in (25,36) for d in range(6)] for s in range(1,8)]
        z = np.array([[float(r[key]) for r in row] for row in a])
        high = max(.01,float(z.max()))
        cmap = LinearSegmentedColormap.from_list('ink',['#f7f9fa',tint])
        ax.pcolormesh(np.arange(13)-.5,np.arange(8)-.5,z,cmap=cmap,
                      vmin=0.,vmax=high,shading='flat',edgecolors='face',linewidth=.25)
        ax.set_xlim(-.5,11.5)
        ax.set_ylim(6.5,-.5)
        ax.set_xticks(range(12),DELAY_NAMES*2,fontsize=9)
        ax.set_yticks(range(7),[f'\u8f68\u8ff9 {i}' for i in range(1,8)])
        ax.xaxis.tick_top()
        ax.tick_params(length=0,pad=5)
        ax.text(-.034,1.30,name,transform=ax.transAxes,fontsize=13,weight='bold',color=tint)
        for x,v in ((.25,25),(.75,36)):
            ax.text(x,1.18,f'{v} km/h',transform=ax.transAxes,ha='center',fontsize=11,weight='bold')
        for y,x in np.ndindex(z.shape):
            label=f'{z[y,x]:.3f}' if int(a[y][x]['finished']) else '\u5931\u8ddf'
            rgb = np.array(cmap(z[y,x]/high)[:3])
            luminance = np.dot(((rgb+.055)/1.055)**2.4,[.2126,.7152,.0722])
            ax.text(x,y,label,ha='center',va='center',color='white' if luminance<.19 else '#101c25')
        ax.axvline(5.5,color='white',lw=4)
        ax.axhline(5.5,color='white',lw=2)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(.067,.032,'\u5217\u4e3a\u53cc\u901a\u9053\u65f6\u5ef6\u6b65\u6570\u8303\u56f4\u3002\u6bcf\u4e2a\u5de5\u51b5\u72ec\u7acb\u8fd0\u884c\u4e00\u6b21\uff1b\u5404\u9762\u677f\u989c\u8272\u6df1\u6d45\u4ec5\u5728\u8be5\u6307\u6807\u5185\u6bd4\u8f83\u3002',fontsize=10,color='#415662')
    fig.text(.945,.032,'SHA256: '+scores['checkpoint_sha256'][:16],fontsize=9,color='#415662',ha='right')
    for ext in ('svg','png'):
        fig.savefig(directory/('matrix.'+ext),dpi=125)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    matrix(p.parse_args().directory)
