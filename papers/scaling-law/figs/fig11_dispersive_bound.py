import math, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt; import numpy as np
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":9,
                     "axes.linewidth":0.7,"xtick.direction":"in","ytick.direction":"in",
                     "xtick.top":True,"ytick.right":True,"mathtext.fontset":"dejavuserif"})
N=8192; dk=64; eps=0.05; PHI=math.pi*math.sqrt(dk)/2
K=lambda fc,P: 2.02*P*PHI/(eps*fc)
Kpre28, Kdec28, Kpre15 = K(28e9,N*N/2), K(28e9,N), K(193.4e12,N*N/2)
RED,GRN,BLU="#B4331F","#2E7D52","#2F5D8A"
fig,ax=plt.subplots(figsize=(6.0,4.0))
D=np.logspace(1.3,6.5,500)
ax.loglog(D,Kpre28/D,"-", color=RED,lw=2.1,label=r"prefill, $P=N^2\!/2$  (28 GHz)",zorder=5)
ax.loglog(D,Kdec28/D,"--",color=GRN,lw=1.9,label=r"decode, $P=N$  (28 GHz)",zorder=5)
ax.loglog(D,Kpre15/D,"-.",color=BLU,lw=1.3,label=r"prefill, $P=N^2\!/2$  (1550 nm)",zorder=4)

tok=1e-3/15
ax.fill_between(D,tok,1e2,color="0.5",alpha=0.09,lw=0,zorder=0)
ax.axhline(tok,color="0.35",lw=0.7,ls=":",zorder=1)
ax.text(24,20,"too slow",fontsize=8.5,color="0.42",style="italic",ha="left",va="center")
ax.text(24,1.15e-4,r"1 ms/token budget  (5 heads $\times$ 3 layers)",
        fontsize=6.9,color="0.32",ha="left",va="bottom")

for B in [256,64,16]:
    d=(N/B)**2/2; t=Kpre28/d
    ax.plot([d],[t],"o",ms=5,color=RED,mec="white",mew=0.9,zorder=7)
    ax.annotate(f"$B={B}$",(d,t),textcoords="offset points",xytext=(8,8),
                fontsize=8,color=RED,zorder=7)

d,t=128,Kdec28/128
ax.plot([d],[t],"s",ms=5.5,color=GRN,mec="white",mew=0.9,zorder=8)
ax.annotate(r"$B=64$:  128 tiles,  1.2 $\mu$s",(d,t),xytext=(40,30),
            textcoords="offset points",fontsize=8,color=GRN,zorder=8,ha="left",
            arrowprops=dict(arrowstyle="-",lw=0.6,color=GRN,shrinkA=1,shrinkB=4))

# the near-coincidence, stated as content: text in the empty lower-right block
ax.annotate("decode at 28 GHz costs about what\n"
            r"prefill costs at 1550 nm  ($1.7\times$ apart)",
            xy=(9.0e4,(Kdec28*Kpre15)**0.5/9.0e4), xytext=(2.6e6,4.0e-8),
            textcoords="data",fontsize=7.5,color="0.28",ha="right",va="center",
            arrowprops=dict(arrowstyle="-",lw=0.6,color="0.5",shrinkA=5,shrinkB=3),zorder=6)

ax.set_xlabel(r"detector tiles $D$")
ax.set_ylabel(r"readout time per shot $T$  (s)")
ax.set_xlim(20,3e6); ax.set_ylim(1e-9,1e2)
leg=ax.legend(frameon=False,fontsize=7.7,loc="upper right",
              bbox_to_anchor=(0.995,0.995),handlelength=2.4,borderaxespad=0.4)
leg.set_zorder(9)
ax.set_title(r"$D\cdot T\;\gtrsim\;C_{\mathrm{geom}}\,P\sqrt{d_k}\,/\,(\epsilon f_c)$",fontsize=10,pad=7)
ax.text(24,2.3e-9,r"$N=8192,\ d_k=64,\ \epsilon=0.05$ rad,  $\Phi_{\mathrm{eff}}\!=\!\Phi$",
        fontsize=7.2,color="0.38",ha="left",va="bottom")
fig.tight_layout()
fig.savefig("/sessions/jolly-lucid-noether/mnt/paper/figs/fig11_dispersive_bound.pdf",bbox_inches="tight")
fig.savefig("/sessions/jolly-lucid-noether/mnt/outputs/fig11_check.png",dpi=200,bbox_inches="tight")
print("ok  ratio dec28/pre1550 =",round(Kdec28/Kpre15,2))
