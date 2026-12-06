import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

fig, ax = plt.subplots(figsize=(20, 11.5))
ax.set_xlim(0, 20); ax.set_ylim(0, 11.5); ax.axis('off')
B = dict(boxstyle="round,pad=0.12,rounding_size=0.18", ec="#7a7a7a", lw=1.2)

def box(x,y,w,h,fc, title, sub="", tsize=15):
    ax.add_patch(patches.FancyBboxPatch((x,y),w,h,facecolor=fc,**B))
    ax.text(x+1.35, y+h/2+0.28, title, fontsize=tsize, weight='800', va='center', ha='left')
    if sub: ax.text(x+1.35, y+h/2-0.42, sub, fontsize=11.5, va='center', ha='left', linespacing=1.3)

def arrow(x1,y,x2): ax.annotate("", xy=(x2,y), xytext=(x1,y),
    arrowprops=dict(arrowstyle="-|>", lw=3, color="black", mutation_scale=32))

# --- Containers ---
ax.add_patch(patches.FancyBboxPatch((0.3,9.85),19.4,1.75,facecolor="#C5D2E8",**B))
ax.add_patch(patches.FancyBboxPatch((0.3,3.55),19.4,2.55,facecolor="#A9ADB3",**B))
ax.add_patch(patches.FancyBboxPatch((0.3,0.65),19.4,2.65,facecolor="#FBE38E",**B))

# --- Icon helpers ---
def icon(x,y,kind):
    # x,y = icon centre, all thin black/blue line style
    c = "#1a5fb4" if y>9.8 else "black"; lw=1.8
    if kind=="configs": # parabolic Poiseuille profile
        ax.plot([x-0.45,x-0.45,x+0.35],[y-0.45,y+0.45,y+0.45],color=c,lw=lw)
        ax.plot([x-0.45,x+0.35],[y-0.45,y-0.45],color=c,lw=lw)
        t=np.linspace(-0.4,0.4,50); ax.plot(x-0.45+0.65*(1-(t/0.45)**2), y+t, color=c, lw=lw)
        for yy in [-0.25,0,0.25]: ax.annotate("",xy=(x+0.15,y+yy),xytext=(x-0.4,y+yy),arrowprops=dict(arrowstyle="->",color=c,lw=1.2))
    elif kind=="validate": # div u = 0
        ax.text(x,y+0.12,r"$\nabla\!\cdot\!u=0$",fontsize=16,ha='center',weight='bold',color=c)
        ax.plot([x+0.25,x+0.45,x+0.7],[y-0.35,y-0.55,y+0.05],color=c,lw=2.5)
        ax.annotate("",xy=(x-0.15,y-0.35),xytext=(x-0.6,y-0.35),arrowprops=dict(arrowstyle="->",color=c))
        ax.annotate("",xy=(x+0.6,y-0.35),xytext=(x+0.15,y-0.35),arrowprops=dict(arrowstyle="->",color=c))
    elif kind=="runner": # u^n -> u* -> u^{n+1} loop
        th=np.linspace(0.3,5.6,80); ax.plot(x+0.5*np.cos(th),y+0.5*np.sin(th),color=c,lw=lw)
        ax.annotate("",xy=(x+0.48,y+0.18),xytext=(x+0.35,y+0.42),arrowprops=dict(arrowstyle="->",color=c,lw=lw))
        ax.text(x,y,r"$u^n\!\to\! u^*$",fontsize=11,ha='center',va='center',weight='bold')
    elif kind=="cavity": # lid-driven cavity
        ax.add_patch(patches.Rectangle((x-0.5,y-0.5),1,1,fill=False,ec="black",lw=lw))
        ax.annotate("",xy=(x+0.45,y+0.58),xytext=(x-0.45,y+0.58),arrowprops=dict(arrowstyle="->",lw=2))
        t=np.linspace(0,5*np.pi,200); r=0.42*np.exp(-0.12*t)
        ax.plot(x+r*np.cos(t), y-0.05+r*np.sin(t)*0.8, color="black", lw=1.4)
    elif kind=="sdf": # cylinder + SDF contours phi=0
        ax.add_patch(patches.Rectangle((x-0.55,y-0.5),1.1,1,fill=False,ec="black",lw=1.2))
        for r in [0.48,0.36,0.24]: ax.add_patch(patches.Circle((x,y),r,fill=False,ec="black",lw=1.2,ls='-' if r==0.24 else '--'))
        ax.text(x+0.28,y+0.32,r"$\phi$=0",fontsize=9,weight='bold')
    elif kind=="mac": # staggered MAC cell
        ax.add_patch(patches.Rectangle((x-0.5,y-0.45),1,0.9,fill=False,ec="black",lw=lw))
        ax.plot(x,y,marker='o',color="black"); ax.text(x+0.06,y+0.06,"p",fontsize=12,weight='bold')
        for s in [-1,1]:
            ax.annotate("",xy=(x+s*0.35,y),xytext=(x+s*0.65,y),arrowprops=dict(arrowstyle="->",lw=1.6))
            ax.annotate("",xy=(x,y+s*0.32),xytext=(x,y+s*0.6),arrowprops=dict(arrowstyle="->",lw=1.6))
        ax.text(x-0.68,y-0.12,"u",fontsize=11,style='italic'); ax.text(x+0.05,y+0.52,"v",fontsize=11,style='italic')
    elif kind=="helmholtz": # decaying TGV
        for i,alpha in enumerate([1,0.55,0.25]):
            t=np.linspace(0,4*np.pi,150); r=0.18+0.05*i
            ax.plot(x-0.4+i*0.4+r*np.cos(t)*alpha, y+r*np.sin(t)*alpha, color="black", lw=1.3, alpha=alpha+0.2)
        ax.text(x,y-0.55,r"$\nu\nabla^2u$",fontsize=11,ha='center')
    elif kind=="projection": # u* -> -grad p -> u^{n+1}
        for dy in [-0.3,0,0.3]: ax.annotate("",xy=(x-0.1,y+dy*0.5),xytext=(x-0.6,y+dy),arrowprops=dict(arrowstyle="->",lw=1.4,connectionstyle="arc3,rad=0.3"))
        for dy in [-0.3,0,0.3]: ax.annotate("",xy=(x+0.6,y+dy),xytext=(x+0.1,y+dy),arrowprops=dict(arrowstyle="->",lw=1.4))
        ax.text(x,y+0.55,r"$u^*\!\to\!-\nabla p\!\to\!u^{n+1}$",fontsize=9,ha='center',weight='bold')
    elif kind=="pressure": # Poisson isobars
        for r in [0.45,0.32,0.19]:
            th=np.linspace(0,2*np.pi,80); ax.plot(x+(r+0.08*np.sin(3*th))*np.cos(th), y+r*np.sin(th), color="black", lw=1.3)
        ax.text(x,y,r"$p$",fontsize=13,ha='center',va='center',weight='bold')
    elif kind=="registry":
        for i in range(3): ax.add_patch(patches.Rectangle((x-0.45+i*0.12,y-0.4+i*0.18),0.75,0.5,fill=False,ec="black",lw=1.3))
        ax.text(x+0.45,y-0.5,"#",fontsize=18,weight='bold')
    elif kind=="ai":
        ax.add_patch(patches.Circle((x-0.45,y),0.18,fill=False,ec="black",lw=lw))
        for dy,a in [(0.35,0.15),(0,0.28),(-0.35,0.2)]:
            ax.plot([x-0.27,x+0.1],[y,y+dy],color="black",lw=1.3)
            ax.add_patch(patches.Ellipse((x+0.35,y+dy),0.45,a*2,fill=False,ec="black",lw=1.3))
    elif kind=="artefacts": # vorticity filmstrip
        ax.add_patch(patches.Rectangle((x-0.6,y-0.35),1.2,0.7,fill=False,ec="black",lw=lw))
        for cx in [-0.35,0,0.35]:
            t=np.linspace(0,3*np.pi,80); ax.plot(x+cx+0.12*np.cos(t)*np.exp(-0.2*t), y+0.12*np.sin(t)*np.exp(-0.2*t), lw=1.1)
    elif kind=="numpy":
        for i,lab in enumerate(['u','v','p']):
            ax.add_patch(patches.Rectangle((x-0.5+i*0.15,y-0.45+i*0.15),0.7,0.6,fill=False,ec="black",lw=1.3))
            ax.text(x-0.15+i*0.15,y-0.15+i*0.15,lab,fontsize=11,weight='bold',ha='center')
    elif kind=="float64":
        ax.add_patch(patches.Rectangle((x-0.5,y-0.35),1,0.7,fill=False,ec="black",lw=lw))
        ax.plot([x-0.5,x+0.5],[y,x*0+y],color="black",lw=0.8); ax.plot([x,x],[y-0.35,y+0.35],color="black",lw=0.8)
        ax.text(x,y-0.55,"0.123456789012345",fontsize=7,ha='center')
    elif kind=="trust":
        for i in range(3): ax.add_patch(patches.Rectangle((x-0.6+i*0.42,y-0.35),0.36,0.7,fill=False,ec="black",lw=1.5,hatch='///' if i==1 else None))

# --- Top row ---
box(0.6,10.15,5.0,1.15,"#E6EDF8","configs","(JSON, schema-frozen)"); icon(1.25,10.72,"configs")
box(7.5,10.15,5.0,1.15,"#E6EDF8","validate"); icon(8.15,10.72,"validate")
box(13.9,10.15,5.0,1.15,"#E6EDF8","runner","(time loop)"); icon(14.55,10.72,"runner")
arrow(5.8,10.72,7.3); arrow(12.7,10.72,13.7)

# --- Green row ---
box(0.6,8.15,6.0,1.45,"#82E37F","benchmark builders","(MMS, Poiseuille, cavity,\nTGV, cylinder, sensitivity)",13)
icon(1.25,8.87,"cavity")
box(7.0,8.15,6.0,1.45,"#82E37F","geometry/SDF","(tiers none/A/B/C,\nghost-cell IB)",13); icon(7.65,8.87,"sdf")
box(13.4,8.15,6.0,1.45,"#82E37F","operators","(MAC div/grad/curl,\nconvection, Laplacian)",13); icon(14.05,8.87,"mac")

# --- Solver row (right-to-left) ---
box(13.4,6.45,6.0,1.25,"#FF9E45","Helmholtz (CN) /","explicit",13); icon(14.05,7.07,"helmholtz")
box(7.0,6.45,6.0,1.25,"#FF9E45","projection","",13); icon(7.65,7.07,"projection")
box(0.6,6.45,6.0,1.25,"#2D9BEA","pressure:","auto/direct/PCG",13); icon(1.25,7.07,"pressure")
arrow(12.0,7.07,13.2); arrow(5.6,7.07,6.8)  # note: arrows point left in original, reversed below
ax.patches[-2].remove(); ax.patches[-1].remove()
ax.annotate("",xy=(12.9,7.07),xytext=(13.3,7.07),arrowprops=dict(arrowstyle="-|>",lw=3,mutation_scale=28))
ax.annotate("",xy=(6.6,7.07),xytext=(6.9,7.07),arrowprops=dict(arrowstyle="-|>",lw=3,mutation_scale=28))
# correct leftward arrows
ax.text(13.15,7.07,"◀",fontsize=28,ha='center',va='center'); ax.text(6.75,7.07,"◀",fontsize=28,ha='center',va='center')

# --- Bottom grey row ---
box(13.4,3.9,6.0,1.7,"#A98FE8","registry","(hashed refs)",14); icon(14.05,4.75,"registry")
box(7.0,3.9,6.0,1.7,"#A98FE8","AI: mutation queue,","control API\nvalidator child, Docker sandbox",13); icon(7.65,4.75,"ai")
box(0.6,3.9,6.0,1.7,"#1EBAAA","artefacts:","HDF5 snapshots, checkpoints,\nfeatures, JSONL, manifest,\nbaseline+hash, STL",11); icon(1.25,4.75,"artefacts")
ax.text(13.15,4.75,"◀",fontsize=28,ha='center',va='center'); ax.text(6.75,4.75,"◀",fontsize=28,ha='center',va='center')

# --- Yellow footer ---
icon(1.0,1.95,"numpy"); ax.text(1.7,2.85,"Solver: NumPy & SciPy only",fontsize=12,weight='bold')
ax.text(1.7,1.55,"optional extras (trimesh, PyAMG, pyvista, sympy)\nfor export/cross-checks only\nTEST FAILS if solver code imports them",fontsize=9,va='top')
icon(7.4,1.95,"float64"); ax.text(8.1,2.85,"All solver arithmetic: float64",fontsize=12,weight='bold')
ax.text(8.1,2.3,"no precision knobs\nconsistent & reproducible",fontsize=10,va='top')
icon(12.9,1.95,"trust"); ax.text(13.6,2.95,"Trust boundaries: geometry owns shape • runner owns\ntime • serialization owns bytes on disk • Nothing outside\ncfd_search/ai/ is allowed to know what a mutation is\nevery design change enters through one validated door",fontsize=9,va='top')
for xx in [6.6,12.2]: ax.plot([xx,xx],[0.85,3.1],color="#999",lw=1)

plt.tight_layout()
plt.savefig("figure.png", dpi=300, bbox_inches='tight')
plt.savefig("figure.pdf", bbox_inches='tight')
print("saved figure.png / figure.pdf")