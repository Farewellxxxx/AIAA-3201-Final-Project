"""Lay out school stereo panels and four consecutive video crops for print."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results" / "school_a6000"
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})

def stereo():
    fig, axes = plt.subplots(2, 3, figsize=(5.65, 2.90))
    for i, scene in enumerate(("Jadeplant", "PianoL")):
        with Image.open(DATA / "stereo" / "visualizations" / f"{scene}.jpg") as image:
            w, h = image.width // 2, image.height // 2
            columns = [(0,0), (w,0), (w,h)]
            for j, (x,y) in enumerate(columns):
                # Remove the original in-image titles identically across the three tiles.
                rgb = image.crop((x,y+35,x+w,y+h))
                ax = axes[i,j]
                ax.imshow(rgb)
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if j == 0:
                    ax.set_ylabel(scene, fontsize=10)
                if i == 0:
                    ax.set_title(["RGB", "Disparity", "Invalid"][j], fontsize=11,pad=2)
    fig.subplots_adjust(left=.06, right=.998, bottom=.01, top=.9, wspace=.025, hspace=.045)
    fig.savefig(HERE/"figures"/"stereo.jpg", dpi=230, bbox_inches="tight",pad_inches=.015)
    plt.close(fig)

def video():
    fig = plt.figure(figsize=(8.5, 2.45))
    grid = fig.add_gridspec(3, 6, width_ratios=(3.6,.62,1,1,1,1))
    frames = [23,24,25,26]
    crop = (0,85,100,146)
    files = DATA/"video"
    with Image.open(files/"comparison_024.jpg") as img:
        scene = img.crop((0,38,640,398))
    ctx = fig.add_subplot(grid[:,0])
    ctx.imshow(scene)
    ctx.add_patch(Rectangle((crop[0],crop[1]),crop[2]-crop[0],crop[3]-crop[1],
                            fill=False,edgecolor="#ffed00",linewidth=1.4))
    ctx.set_title("Frame 24, full view", fontsize=10, pad=3)
    ctx.axis("off")
    for j, frame in enumerate(frames):
        with Image.open(files/f"comparison_{frame:03d}.jpg") as img:
            for i, name in enumerate(["RGB","DA V2","VDA"]):
                x,y=i*640,38
                ax=fig.add_subplot(grid[i,j+2])
                ax.imshow(img.crop((x+crop[0],y+crop[1],x+crop[2],y+crop[3])))
                ax.axis("off")
                if i == 0:
                    ax.set_title(f"{frame}",fontsize=10,pad=2)
                if j == 0:
                    ax.text(-.08,.5,name,ha="right",va="center",fontsize=9,transform=ax.transAxes)
    fig.subplots_adjust(left=.005,right=.998,top=.88,bottom=.01,wspace=.035,hspace=.035)
    fig.savefig(HERE/"figures"/"video.jpg",dpi=250,bbox_inches="tight",pad_inches=.01)
    plt.close(fig)

if __name__ == "__main__":
    stereo()
    video()
