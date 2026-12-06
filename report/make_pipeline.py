"""Draw the model schematic as editable text and vectors in a PDF."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(10.4, 2.85))
ax.set(xlim=(0, 100), ylim=(0, 29))
ax.axis("off")
navy, green, plum = "#244963", "#176b60", "#71466a"

def block(x, y, w, h, title, detail, color, fill):
    ax.add_patch(FancyBboxPatch((x,y), w, h, boxstyle="round,pad=.15,rounding_size=.65",
        facecolor=fill, edgecolor=color, linewidth=.95))
    ax.text(x+w/2, y+h*.65, title, color=color, ha="center", va="center",
            fontsize=11.8, fontweight="bold")
    ax.text(x+w/2, y+h*.30, detail, color="#23323c", ha="center", va="center", fontsize=10.2)

def arrow(points, color):
    for p,q in zip(points[:-2], points[1:-1]):
        ax.plot([p[0],q[0]],[p[1],q[1]],lw=1.4,c=color,solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", color=color,
        mutation_scale=12, linewidth=1.4, shrinkA=0, shrinkB=0))

block(.5,17,13,7,"Input","RGB image",navy,"#f2f6f9")
block(19,17,20,7,"UniDepthV2","metric prediction",navy,"#f2f6f9")
block(45,17,23,7,"Frozen base","scale + 4 updates",navy,"#f2f6f9")
block(76,17,23,7,"Refined depth","resample base",green,"#e6f3ee")
block(14,2,27,7,"SAM + superpixels","object / part boundaries",plum,"#f5eef4")
block(47,2,25,7,"Boundary geometry","gate, normals, offset",plum,"#f5eef4")
block(78,2,21,7,"Velocity network","normal displacement",green,"#e6f3ee")
arrow([(13.6,20.5),(18.7,20.5)],navy)
arrow([(39.2,20.5),(44.7,20.5)],navy)
arrow([(68.2,20.5),(75.7,20.5)],navy)
arrow([(7,16.8),(7,5.5),(13.7,5.5)],plum)
arrow([(29,16.8),(29,9.3)],navy)
arrow([(41.2,5.5),(46.7,5.5)],plum)
arrow([(58.5,16.8),(58.5,9.3)],navy)
arrow([(72.2,5.5),(77.7,5.5)],plum)
arrow([(88.5,9.2),(88.5,16.7)],green)
ax.text(89.9,12.6,"≤4 px",va="center",color=green,fontsize=10.7)
fig.subplots_adjust(left=.001,right=.999,top=1,bottom=0)
fig.savefig(Path(__file__).parent/"figures"/"pipeline.pdf",bbox_inches="tight",pad_inches=.02)
