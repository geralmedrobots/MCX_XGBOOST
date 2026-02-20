# extract data from csv files and plot them
import matplotlib.pyplot as plt

def plot_csv(filename: str, title: str):
    wavelengths = []
    extinction_coefficients = []
    with open(filename, "r") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split(",")
            wavelengths.append(float(parts[0]))
            extinction_coefficients.append(float(parts[1]))

    plt.figure()
    plt.plot(wavelengths, extinction_coefficients, label=title)
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Extinction Coefficient")
    plt.title(title)
    plt.legend()
    plt.show()


plot_csv("data/qe.csv", "Quantum Efficiency")