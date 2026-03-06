# Read line by line the relative error from the log file and plot it
# Range relative error: StO2=10.78%  cHb=15.98%  blood=10.59%  mel=15.27% p=13.63% w1=22.31% w2=22.91% w3=15.83% w4=21.15% w5=12.52%
# Range relative error: StO2= 8.39%  cHb=14.04%  blood= 8.09%  mel=14.68% p=10.75% w1=27.63% w2=27.43% w3=13.28% w4=23.64% w5=11.05%
# Range relative error: StO2= 7.20%  cHb=11.91%  blood= 6.74%  mel=13.36% p= 9.21% w1=27.17% w2=26.32% w3=11.67% w4=23.04% w5=10.09%
# Range relative error: StO2= 5.33%  cHb=11.11%  blood= 5.90%  mel=10.54% p= 8.42% w1=28.19% w2=27.85% w3=10.02% w4=22.47% w5= 9.61%
# Range relative error: StO2= 4.29%  cHb= 9.28%  blood= 5.46%  mel= 8.42% p= 6.61% w1=26.88% w2=28.83% w3= 8.55% w4=22.99% w5= 9.00%
import re
import matplotlib.pyplot as plt

def plot_relative_error(log_file: str):
    with open(log_file, "r") as f:
        lines = f.readlines()

    sto2_errors = []
    cHb_errors = []
    blood_errors = []
    mel_errors = []
    p_errors = []
    w1_errors = []
    w2_errors = []
    w3_errors = []
    w4_errors = []
    w5_errors = []

    key_order = ["StO2", "cHb", "blood", "mel", "p", "w1", "w2", "w3", "w4", "w5"]

    for line in lines:
        if "Range relative error" not in line:
            continue

        # Robustly grab key=value% pairs regardless of spacing
        matches = re.findall(r"(\w+)=\s*([\d.]+)%", line)
        values = {k: float(v) for k, v in matches}
        if not all(k in values for k in key_order):
            continue

        sto2_errors.append(values["StO2"])
        cHb_errors.append(values["cHb"])
        blood_errors.append(values["blood"])
        mel_errors.append(values["mel"])
        p_errors.append(values["p"])
        w1_errors.append(values["w1"])
        w2_errors.append(values["w2"])
        w3_errors.append(values["w3"])
        w4_errors.append(values["w4"])
        w5_errors.append(values["w5"])

    plt.figure(figsize=(10, 6))

    # Plot against actual sample counts for correct spacing
    sample_counts = [100, 500, 1000, 2000, 5000]
    x = sample_counts if len(sto2_errors) == len(sample_counts) else range(len(sto2_errors))

    plt.plot(x, sto2_errors, label="StO2")
    plt.plot(x, cHb_errors, label="cHb")
    plt.plot(x, blood_errors, label="blood")
    plt.plot(x, mel_errors, label="mel")
    plt.plot(x, p_errors, label="p")
    plt.plot(x, w1_errors, label="w1")
    plt.plot(x, w2_errors, label="w2")
    plt.plot(x, w3_errors, label="w3")
    plt.plot(x, w4_errors, label="w4")
    plt.plot(x, w5_errors, label="w5")

    if len(sto2_errors) == len(sample_counts):
        plt.xticks(sample_counts, sample_counts)

    plt.xlabel("Number of training samples")
    plt.ylabel("Relative Error (%)")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_relative_error("relative_error_100_500_1000_5000.txt")