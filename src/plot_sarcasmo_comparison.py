import matplotlib.pyplot as plt
import numpy as np

def main():
    # Nombres de los modelos
    models = ["LSTM_BASE", "GRU_BASE", "ENSEMBLE", "GRU_MHA"]

    # Métricas (puedes ajustar estos valores si cambian)
    acc = [0.30, 0.30, 0.30, 0.80]
    f1_macro = [0.1538, 0.1538, 0.1538, 0.78]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    # Barras de accuracy y F1 (lado a lado)
    rects1 = ax.bar(x - width/2, acc, width, label="Accuracy")
    rects2 = ax.bar(x + width/2, f1_macro, width, label="F1 macro")

    # Etiquetas y detalles
    ax.set_ylabel("Valor métrico")
    ax.set_title("Comparación en set de sarcasmo / jerga")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15)
    ax.legend()

    # Mostrar valores encima de cada barra
    def autolabel(rects):
        for r in rects:
            height = r.get_height()
            ax.annotate(f"{height:.2f}",
                        xy=(r.get_x() + r.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom")

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
