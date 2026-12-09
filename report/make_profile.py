"""Plot a depth cross-section at the center of the bookstore's detail crop."""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nyu", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--base-method", default="base")
    parser.add_argument("--final-method", default="four_13")
    parser.add_argument("--output", type=Path, default=HERE / "figures" / "profile.pdf")
    args = parser.parse_args()
    image_id, column = 87, 402
    rows = np.arange(234, 265)
    with h5py.File(args.nyu, "r") as mat:
        rgb = mat["images"][image_id].transpose(2, 1, 0)
        gt = mat["depths"][image_id].T[rows, column]
    arrays = [np.load(args.predictions/method/"0087.npy", allow_pickle=False)
              for method in [args.base_method, args.final_method]]
    fig, (ax,bx) = plt.subplots(1,2,figsize=(5.0,2.10),
                                 gridspec_kw={"width_ratios":[1,1.55]})
    plt.rcParams["pdf.fonttype"] = 42
    x0,x1,y0,y1 = 337,469,176,283
    ax.imshow(rgb[y0:y1,x0:x1])
    x = column-x0
    ax.plot([x,x], [rows.min()-y0,rows.max()-y0], color="black", lw=3.6)
    ax.plot([x,x], [rows.min()-y0,rows.max()-y0], color="#fff174", lw=1.9)
    ax.axis("off")
    ax.set_title("Bookstore, ID 87",fontsize=10,pad=2)
    bx.plot(rows,gt, color="#333333",lw=1.6,label="Filled GT", ls=":")
    bx.plot(rows,arrays[0][rows,column],color="#284f7b",lw=1.8,label="Base")
    bx.plot(rows,arrays[1][rows,column],color="#b2541c",lw=1.6,label="Final",ls="--")
    bx.set(xlabel="Image row (px)",ylabel="Depth (m)", xlim=(rows.min(),rows.max()),ylim=(0,12))
    bx.set_yticks([0,3,6,9,12])
    bx.spines[["top","right"]].set_visible(False)
    bx.tick_params(labelsize=8)
    bx.legend(loc="upper right", fontsize=7.3, frameon=False,handlelength=1.6)
    fig.subplots_adjust(left=.01,right=.99,top=.96,bottom=.24,wspace=.38)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output,dpi=220,bbox_inches="tight",pad_inches=.025)
    plt.close(fig)

if __name__=="__main__":
    main()
