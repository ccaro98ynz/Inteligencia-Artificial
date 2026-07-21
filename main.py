from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg,
    NavigationToolbar2Tk,
)
from matplotlib.figure import Figure

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


# ==========================================================
# RUTAS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "data" / "ram_samples.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "ram_doctor.pkl"
MODEL_INFO_PATH = MODEL_DIR / "model_info.pkl"

TARGET_COLUMN = "estado_ram"
RANDOM_STATE = 42


# ==========================================================
# ENTRENAMIENTO
# ==========================================================

def load_dataset() -> pd.DataFrame:
    """Carga y valida el dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "No se encontró data/ram_samples.csv.\n\n"
            "Ejecuta primero:\n"
            "python -m src.dataset.generator"
        )

    dataset = pd.read_csv(DATASET_PATH)

    if dataset.empty:
        raise ValueError("El dataset está vacío.")

    if TARGET_COLUMN not in dataset.columns:
        raise ValueError(
            f"El dataset no contiene la columna '{TARGET_COLUMN}'."
        )

    return dataset


def train_models(dataset: pd.DataFrame) -> dict:
    """Entrena Árbol de Decisión y Random Forest."""

    X = dataset.drop(columns=[TARGET_COLUMN])
    y = dataset[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = {
        "Árbol de Decisión": DecisionTreeClassifier(
            criterion="entropy",
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results = {}

    for model_name, model in models.items():
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        results[model_name] = {
            "model": model,
            "predictions": predictions,
            "accuracy": accuracy_score(
                y_test,
                predictions,
            ),
            "precision": precision_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            ),
            "recall": recall_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            ),
            "f1": f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            ),
            "report": classification_report(
                y_test,
                predictions,
                zero_division=0,
            ),
        }

    best_name = max(
        results,
        key=lambda name: results[name]["f1"],
    )

    best_result = results[best_name]
    best_model = best_result["model"]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        best_model,
        MODEL_PATH,
    )

    joblib.dump(
        {
            "model_name": best_name,
            "accuracy": best_result["accuracy"],
            "precision": best_result["precision"],
            "recall": best_result["recall"],
            "f1": best_result["f1"],
            "features": list(X.columns),
            "classes": list(best_model.classes_),
        },
        MODEL_INFO_PATH,
    )

    return {
        "dataset": dataset,
        "features": list(X.columns),
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "models": results,
        "best_name": best_name,
        "best_result": best_result,
    }


# ==========================================================
# INTERFAZ
# ==========================================================

class RamDoctorApp(tk.Tk):

    def __init__(self):
        super().__init__()

        self.title(
            "RAM Doctor AI - Información del modelo"
        )

        self.geometry("1250x780")
        self.minsize(1050, 680)

        self.dataset = None
        self.training_data = None
        self.figure_canvases = []

        self.configure(bg="#f0f0f0")

        self.configure_styles()
        self.create_menu()
        self.create_header()
        self.create_notebook()
        self.create_status_bar()

        self.after(
            200,
            self.load_and_train,
        )

    # ------------------------------------------------------
    # ESTILOS
    # ------------------------------------------------------

    def configure_styles(self):
        style = ttk.Style(self)

        try:
            style.theme_use("vista")
        except tk.TclError:
            style.theme_use("clam")

        style.configure(
            "Header.TLabel",
            font=("Segoe UI", 20, "bold"),
        )

        style.configure(
            "Subtitle.TLabel",
            font=("Segoe UI", 10),
        )

        style.configure(
            "Section.TLabel",
            font=("Segoe UI", 12, "bold"),
        )

        style.configure(
            "MetricTitle.TLabel",
            font=("Segoe UI", 9),
        )

        style.configure(
            "MetricValue.TLabel",
            font=("Segoe UI", 18, "bold"),
        )

        style.configure(
            "Treeview",
            rowheight=28,
            font=("Segoe UI", 9),
        )

        style.configure(
            "Treeview.Heading",
            font=("Segoe UI", 9, "bold"),
        )

    # ------------------------------------------------------
    # MENÚ Y CABECERA
    # ------------------------------------------------------

    def create_menu(self):
        menu_bar = tk.Menu(self)

        file_menu = tk.Menu(
            menu_bar,
            tearoff=0,
        )

        file_menu.add_command(
            label="Actualizar entrenamiento",
            command=self.load_and_train,
        )

        file_menu.add_separator()

        file_menu.add_command(
            label="Salir",
            command=self.destroy,
        )

        menu_bar.add_cascade(
            label="Archivo",
            menu=file_menu,
        )

        help_menu = tk.Menu(
            menu_bar,
            tearoff=0,
        )

        help_menu.add_command(
            label="Acerca del proyecto",
            command=self.show_about,
        )

        menu_bar.add_cascade(
            label="Ayuda",
            menu=help_menu,
        )

        self.config(menu=menu_bar)

    def create_header(self):
        header = ttk.Frame(
            self,
            padding=(20, 15),
        )

        header.pack(
            fill="x",
        )

        title_container = ttk.Frame(header)
        title_container.pack(
            side="left",
            fill="x",
            expand=True,
        )

        ttk.Label(
            title_container,
            text="RAM Doctor AI",
            style="Header.TLabel",
        ).pack(anchor="w")

        ttk.Label(
            title_container,
            text=(
                "Sistema inteligente para clasificar "
                "problemas relacionados con memoria RAM"
            ),
            style="Subtitle.TLabel",
        ).pack(anchor="w")

        self.train_button = ttk.Button(
            header,
            text="Entrenar y actualizar",
            command=self.load_and_train,
        )

        self.train_button.pack(
            side="right",
            padx=10,
        )

    # ------------------------------------------------------
    # PESTAÑAS
    # ------------------------------------------------------

    def create_notebook(self):
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=(0, 10),
        )

        self.summary_tab = ttk.Frame(
            self.notebook,
            padding=15,
        )

        self.samples_tab = ttk.Frame(
            self.notebook,
            padding=10,
        )

        self.distribution_tab = ttk.Frame(
            self.notebook,
        )

        self.frequency_tab = ttk.Frame(
            self.notebook,
        )

        self.comparison_tab = ttk.Frame(
            self.notebook,
        )

        self.confusion_tab = ttk.Frame(
            self.notebook,
        )

        self.importance_tab = ttk.Frame(
            self.notebook,
        )

        self.report_tab = ttk.Frame(
            self.notebook,
            padding=10,
        )

        self.notebook.add(
            self.summary_tab,
            text="Resumen",
        )

        self.notebook.add(
            self.samples_tab,
            text="Muestras",
        )

        self.notebook.add(
            self.distribution_tab,
            text="Distribución",
        )

        self.notebook.add(
            self.frequency_tab,
            text="Variables",
        )

        self.notebook.add(
            self.comparison_tab,
            text="Modelos",
        )

        self.notebook.add(
            self.confusion_tab,
            text="Matriz de confusión",
        )

        self.notebook.add(
            self.importance_tab,
            text="Importancia",
        )

        self.notebook.add(
            self.report_tab,
            text="Reporte",
        )

    def create_status_bar(self):
        self.status_variable = tk.StringVar(
            value="Esperando..."
        )

        status_bar = ttk.Label(
            self,
            textvariable=self.status_variable,
            relief="sunken",
            anchor="w",
            padding=(8, 4),
        )

        status_bar.pack(
            side="bottom",
            fill="x",
        )

    # ------------------------------------------------------
    # PROCESAMIENTO
    # ------------------------------------------------------

    def load_and_train(self):
        self.train_button.config(
            state="disabled"
        )

        self.status_variable.set(
            "Cargando dataset y entrenando modelos..."
        )

        self.update_idletasks()

        try:
            self.dataset = load_dataset()

            self.training_data = train_models(
                self.dataset
            )

            self.refresh_interface()

            self.status_variable.set(
                "Entrenamiento terminado correctamente."
            )

        except Exception as error:
            self.status_variable.set(
                "Ocurrió un error."
            )

            messagebox.showerror(
                "Error",
                str(error),
            )

        finally:
            self.train_button.config(
                state="normal"
            )

    def refresh_interface(self):
        self.clear_figures()

        self.show_summary()
        self.show_samples()
        self.show_distribution_chart()
        self.show_frequency_chart()
        self.show_model_comparison()
        self.show_confusion_matrix()
        self.show_feature_importance()
        self.show_classification_report()

    # ------------------------------------------------------
    # RESUMEN
    # ------------------------------------------------------

    def clear_frame(self, frame):
        for widget in frame.winfo_children():
            widget.destroy()

    def show_summary(self):
        self.clear_frame(self.summary_tab)

        information_frame = ttk.LabelFrame(
            self.summary_tab,
            text="Objetivo del modelo",
            padding=15,
        )

        information_frame.pack(
            fill="x",
            pady=(0, 15),
        )

        objective = (
            "El modelo tiene como objetivo clasificar el estado "
            "de una memoria RAM utilizando síntomas observables y "
            "resultados de pruebas básicas. Puede diferenciar entre "
            "RAM saludable, mal contacto, incompatibilidad o mala "
            "configuración y memoria defectuosa."
        )

        ttk.Label(
            information_frame,
            text=objective,
            wraplength=1050,
            justify="left",
        ).pack(anchor="w")

        best_name = self.training_data["best_name"]
        best_result = self.training_data["best_result"]

        metrics_frame = ttk.Frame(
            self.summary_tab,
        )

        metrics_frame.pack(
            fill="x",
            pady=10,
        )

        metrics = [
            (
                "Mejor modelo",
                best_name,
            ),
            (
                "Exactitud",
                f"{best_result['accuracy'] * 100:.2f}%",
            ),
            (
                "Precisión macro",
                f"{best_result['precision'] * 100:.2f}%",
            ),
            (
                "Recall macro",
                f"{best_result['recall'] * 100:.2f}%",
            ),
            (
                "F1 macro",
                f"{best_result['f1'] * 100:.2f}%",
            ),
            (
                "Muestras",
                f"{len(self.dataset):,}",
            ),
        ]

        for column, (title, value) in enumerate(metrics):
            metrics_frame.columnconfigure(
                column,
                weight=1,
            )

            card = ttk.LabelFrame(
                metrics_frame,
                padding=12,
            )

            card.grid(
                row=0,
                column=column,
                sticky="nsew",
                padx=5,
            )

            ttk.Label(
                card,
                text=title,
                style="MetricTitle.TLabel",
            ).pack()

            ttk.Label(
                card,
                text=value,
                style="MetricValue.TLabel",
            ).pack(pady=(5, 0))

        details = ttk.LabelFrame(
            self.summary_tab,
            text="Información del conjunto de datos",
            padding=15,
        )

        details.pack(
            fill="both",
            expand=True,
            pady=(10, 0),
        )

        text = (
            f"Archivo: {DATASET_PATH}\n"
            f"Muestras de entrenamiento: "
            f"{len(self.training_data['X_train']):,}\n"
            f"Muestras de prueba: "
            f"{len(self.training_data['X_test']):,}\n"
            f"Variables de entrada: "
            f"{len(self.training_data['features'])}\n"
            f"Estados de RAM: "
            f"{self.dataset[TARGET_COLUMN].nunique()}\n\n"
            "Algoritmos comparados:\n"
            "• Árbol de Decisión\n"
            "• Random Forest\n\n"
            "El mejor modelo se selecciona utilizando el "
            "F1-score macro, para tomar en cuenta todas las clases."
        )

        ttk.Label(
            details,
            text=text,
            justify="left",
        ).pack(anchor="nw")

    # ------------------------------------------------------
    # MUESTRAS
    # ------------------------------------------------------

    def show_samples(self):
        self.clear_frame(self.samples_tab)

        ttk.Label(
            self.samples_tab,
            text="Primeras muestras del dataset",
            style="Section.TLabel",
        ).pack(
            anchor="w",
            pady=(0, 10),
        )

        container = ttk.Frame(
            self.samples_tab,
        )

        container.pack(
            fill="both",
            expand=True,
        )

        columns = list(self.dataset.columns)

        tree = ttk.Treeview(
            container,
            columns=columns,
            show="headings",
        )

        vertical_scroll = ttk.Scrollbar(
            container,
            orient="vertical",
            command=tree.yview,
        )

        horizontal_scroll = ttk.Scrollbar(
            container,
            orient="horizontal",
            command=tree.xview,
        )

        tree.configure(
            yscrollcommand=vertical_scroll.set,
            xscrollcommand=horizontal_scroll.set,
        )

        tree.grid(
            row=0,
            column=0,
            sticky="nsew",
        )

        vertical_scroll.grid(
            row=0,
            column=1,
            sticky="ns",
        )

        horizontal_scroll.grid(
            row=1,
            column=0,
            sticky="ew",
        )

        container.rowconfigure(
            0,
            weight=1,
        )

        container.columnconfigure(
            0,
            weight=1,
        )

        for column in columns:
            tree.heading(
                column,
                text=column.replace("_", " ").title(),
            )

            width = 220 if column == TARGET_COLUMN else 145

            tree.column(
                column,
                width=width,
                minwidth=100,
                anchor="center",
            )

        for _, row in self.dataset.head(100).iterrows():
            tree.insert(
                "",
                "end",
                values=list(row),
            )

    # ------------------------------------------------------
    # UTILIDAD PARA GRÁFICAS
    # ------------------------------------------------------

    def clear_figures(self):
        for canvas in self.figure_canvases:
            try:
                canvas.get_tk_widget().destroy()
            except tk.TclError:
                pass

        self.figure_canvases.clear()

    def embed_figure(
        self,
        frame: ttk.Frame,
        figure: Figure,
    ):
        self.clear_frame(frame)

        canvas = FigureCanvasTkAgg(
            figure,
            master=frame,
        )

        canvas.draw()

        toolbar = NavigationToolbar2Tk(
            canvas,
            frame,
            pack_toolbar=False,
        )

        toolbar.update()
        toolbar.pack(
            side="bottom",
            fill="x",
        )

        canvas.get_tk_widget().pack(
            side="top",
            fill="both",
            expand=True,
        )

        self.figure_canvases.append(canvas)

    # ------------------------------------------------------
    # GRÁFICAS
    # ------------------------------------------------------

    def show_distribution_chart(self):
        counts = (
            self.dataset[TARGET_COLUMN]
            .value_counts()
            .sort_values()
        )

        figure = Figure(
            figsize=(10, 6),
            dpi=100,
        )

        axis = figure.add_subplot(111)

        bars = axis.barh(
            counts.index,
            counts.values,
        )

        axis.set_title(
            "Distribución de muestras por estado de RAM"
        )

        axis.set_xlabel(
            "Cantidad de muestras"
        )

        for bar, value in zip(bars, counts.values):
            axis.text(
                value,
                bar.get_y() + bar.get_height() / 2,
                f" {value:,}",
                va="center",
            )

        figure.tight_layout()

        self.embed_figure(
            self.distribution_tab,
            figure,
        )

    def show_frequency_chart(self):
        features = self.dataset.drop(
            columns=[TARGET_COLUMN]
        )

        frequencies = (
            features.mean()
            .mul(100)
            .sort_values()
        )

        figure = Figure(
            figsize=(10, 7),
            dpi=100,
        )

        axis = figure.add_subplot(111)

        axis.barh(
            frequencies.index,
            frequencies.values,
        )

        axis.set_title(
            "Frecuencia de síntomas y pruebas"
        )

        axis.set_xlabel(
            "Porcentaje de muestras (%)"
        )

        axis.set_ylabel(
            "Variable"
        )

        figure.tight_layout()

        self.embed_figure(
            self.frequency_tab,
            figure,
        )

    def show_model_comparison(self):
        model_names = list(
            self.training_data["models"].keys()
        )

        accuracies = [
            self.training_data["models"][name]["accuracy"] * 100
            for name in model_names
        ]

        f1_scores = [
            self.training_data["models"][name]["f1"] * 100
            for name in model_names
        ]

        figure = Figure(
            figsize=(9, 6),
            dpi=100,
        )

        axis = figure.add_subplot(111)

        positions = range(len(model_names))
        width = 0.35

        axis.bar(
            [position - width / 2 for position in positions],
            accuracies,
            width,
            label="Exactitud",
        )

        axis.bar(
            [position + width / 2 for position in positions],
            f1_scores,
            width,
            label="F1 macro",
        )

        axis.set_title(
            "Comparación de modelos"
        )

        axis.set_ylabel(
            "Resultado (%)"
        )

        axis.set_xticks(
            list(positions),
            model_names,
        )

        axis.set_ylim(0, 105)
        axis.legend()

        figure.tight_layout()

        self.embed_figure(
            self.comparison_tab,
            figure,
        )

    def show_confusion_matrix(self):
        best_result = self.training_data["best_result"]

        y_test = self.training_data["y_test"]
        predictions = best_result["predictions"]

        labels = best_result["model"].classes_

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=labels,
        )

        figure = Figure(
            figsize=(9, 7),
            dpi=100,
        )

        axis = figure.add_subplot(111)

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=labels,
        )

        display.plot(
            ax=axis,
            cmap="Blues",
            colorbar=False,
            xticks_rotation=25,
        )

        axis.set_title(
            "Matriz de confusión del mejor modelo"
        )

        figure.tight_layout()

        self.embed_figure(
            self.confusion_tab,
            figure,
        )

    def show_feature_importance(self):
        best_name = self.training_data["best_name"]
        best_model = self.training_data["best_result"]["model"]

        importance = pd.Series(
            best_model.feature_importances_,
            index=self.training_data["features"],
        ).sort_values()

        figure = Figure(
            figsize=(10, 7),
            dpi=100,
        )

        axis = figure.add_subplot(111)

        axis.barh(
            importance.index,
            importance.values,
        )

        axis.set_title(
            f"Importancia de variables — {best_name}"
        )

        axis.set_xlabel(
            "Importancia"
        )

        figure.tight_layout()

        self.embed_figure(
            self.importance_tab,
            figure,
        )

    # ------------------------------------------------------
    # REPORTE
    # ------------------------------------------------------

    def show_classification_report(self):
        self.clear_frame(self.report_tab)

        best_name = self.training_data["best_name"]
        report = self.training_data["best_result"]["report"]

        ttk.Label(
            self.report_tab,
            text=f"Reporte de clasificación — {best_name}",
            style="Section.TLabel",
        ).pack(
            anchor="w",
            pady=(0, 10),
        )

        text_frame = ttk.Frame(
            self.report_tab,
        )

        text_frame.pack(
            fill="both",
            expand=True,
        )

        report_text = tk.Text(
            text_frame,
            font=("Consolas", 11),
            wrap="none",
        )

        vertical_scroll = ttk.Scrollbar(
            text_frame,
            orient="vertical",
            command=report_text.yview,
        )

        horizontal_scroll = ttk.Scrollbar(
            text_frame,
            orient="horizontal",
            command=report_text.xview,
        )

        report_text.configure(
            yscrollcommand=vertical_scroll.set,
            xscrollcommand=horizontal_scroll.set,
        )

        report_text.grid(
            row=0,
            column=0,
            sticky="nsew",
        )

        vertical_scroll.grid(
            row=0,
            column=1,
            sticky="ns",
        )

        horizontal_scroll.grid(
            row=1,
            column=0,
            sticky="ew",
        )

        text_frame.rowconfigure(
            0,
            weight=1,
        )

        text_frame.columnconfigure(
            0,
            weight=1,
        )

        report_text.insert(
            "1.0",
            report,
        )

        report_text.config(
            state="disabled",
        )

    # ------------------------------------------------------
    # ACERCA DE
    # ------------------------------------------------------

    def show_about(self):
        messagebox.showinfo(
            "Acerca de RAM Doctor AI",
            (
                "RAM Doctor AI\n\n"
                "Sistema de clasificación de problemas "
                "relacionados con memoria RAM.\n\n"
                "Alumno: Carlos Alberto Yañez Caro\n"
                "Materia: Introducción a la Inteligencia Artificial"
            ),
        )


if __name__ == "__main__":
    app = RamDoctorApp()
    app.mainloop()