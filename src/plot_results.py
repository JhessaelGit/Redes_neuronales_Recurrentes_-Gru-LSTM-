import matplotlib.pyplot as plt

# Resultados de F1 sacados de tus pruebas
results_f1 = {
    "Prueba 1": {"LSTM": 0.6664, "GRU": 0.6691, "BiLSTM": 0.6647},
    "Prueba 2": {"LSTM": 0.6423, "GRU": 0.6473, "BiLSTM": 0.6672},
    "Prueba 3": {"LSTM": 0.6419, "GRU": 0.6638, "BiLSTM": 0.6650},
    "Prueba 4": {"LSTM": 0.6688, "GRU": 0.6521, "BiLSTM": 0.6730},
    "Prueba 5": {"LSTM": 0.6209, "GRU": 0.6202, "BiLSTM": 0.6222},
    "Prueba 6": {"LSTM": 0.6387, "GRU": 0.6543, "BiLSTM": 0.6471},
    "Prueba 8": {"LSTM": 0.6714, "GRU": 0.6924, "BiLSTM": 0.6925},
}

tests = list(results_f1.keys())
models = ["LSTM", "GRU", "BiLSTM"]

# --------- GRÁFICO 1: barras ---------
x = range(len(tests))
width = 0.25

plt.figure()
for i, model in enumerate(models):
    vals = [results_f1[t][model] for t in tests]
    xs = [xi + (i-1)*width for xi in x]
    plt.bar(xs, vals, width=width, label=model)

plt.xticks(range(len(tests)), tests, rotation=45)
plt.ylabel("F1 (Test)")
plt.title("Comparación F1 entre modelos por prueba")
plt.legend()
plt.tight_layout()
plt.savefig("graficos_F1_barras.png", dpi=300)

# --------- GRÁFICO 2: líneas ---------
plt.figure()
for model in models:
    vals = [results_f1[t][model] for t in tests]
    plt.plot(tests, vals, marker="o", label=model)

plt.xticks(rotation=45)
plt.ylabel("F1 (Test)")
plt.title("Evolución del F1 por modelo")
plt.legend()
plt.tight_layout()
plt.savefig("graficos_F1_lineas.png", dpi=300)

print("Gráficos generados y guardados en la carpeta del proyecto.")
