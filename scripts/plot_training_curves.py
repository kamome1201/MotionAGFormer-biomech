import re
import matplotlib.pyplot as plt

def parse_log(path):
    epochs = []
    mpjpe = []
    p_mpjpe = []
    acc = []

    current_epoch = None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = re.search(r"\[INFO\] epoch (\d+)", line)
            if m:
                current_epoch = int(m.group(1))

            m = re.search(r"Protocol #1 Error \(MPJPE\): ([0-9.]+)", line)
            if m and current_epoch is not None:
                epochs.append(current_epoch)
                mpjpe.append(float(m.group(1)))

            m = re.search(r"Acceleration error: ([0-9.]+)", line)
            if m:
                acc.append(float(m.group(1)))

            m = re.search(r"Protocol #2 Error \(P-MPJPE\): ([0-9.]+)", line)
            if m:
                p_mpjpe.append(float(m.group(1)))

    return epochs, mpjpe, p_mpjpe, acc


def plot_one(x, y1, y2, ylabel, outpath, label1="baseline", label2="ours"):
    plt.figure(figsize=(7, 5))
    plt.plot(x, y1, label=label1)
    plt.plot(x, y2, label=label2)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


if __name__ == "__main__":
    e1, mp1, pm1, ac1 = parse_log("logs_baseline_30ep.txt")
    e2, mp2, pm2, ac2 = parse_log("logs_mfmlp_30ep.txt")

    plot_one(e1, mp1, mp2, "MPJPE [mm]", "curve_mpjpe.png")
    plot_one(e1, pm1, pm2, "P-MPJPE [mm]", "curve_pmpjpe.png")
    plot_one(e1, ac1, ac2, "Acceleration error [mm/s^2]", "curve_acc.png")