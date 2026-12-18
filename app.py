import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageDraw
from tensorflow import keras

from symbols import CLASSES, PREDICTION_MODES, format_score, prepare_image, rank_predictions, symbol_type

CANVAS_SIZE = 360
DRAW_SIZE = CANVAS_SIZE - 2
RESULT_SIZE = 224
PANEL_GAP = 12
PERCENT_SIZE = CANVAS_SIZE - RESULT_SIZE - PANEL_GAP
BRUSH_SIZE = 13
BACKGROUND = "#e9e9eb"
SURFACE = "#f7f7f8"
TEXT = "#242428"
BORDER = "#b9b9be"
TRACK = "#dcdce1"
BAR_COLORS = ("#4e4e58", "#767680", "#93939d")
BAR_WIDTH = 87
MODEL_PATH = Path(__file__).with_name("model.keras")


class DrawingApp:
    def __init__(self, root, model):
        self.model = model
        self.last_point = None
        self.scores = None
        self.image = Image.new("L", (DRAW_SIZE, DRAW_SIZE), "white")
        self.pen = ImageDraw.Draw(self.image)
        self.result = tk.StringVar()
        self.mode = tk.StringVar(value=PREDICTION_MODES[0])

        root.title("Распознавание букв и знаков")
        root.configure(bg=BACKGROUND)
        root.resizable(False, False)
        panel = tk.Frame(root, bg=BACKGROUND, padx=18, pady=18)
        panel.grid()

        self.canvas = tk.Canvas(
            panel, width=DRAW_SIZE, height=DRAW_SIZE, bg="white", bd=0,
            highlightthickness=1, highlightbackground=BORDER, cursor="crosshair",
        )
        self.canvas.grid(row=0, column=0, sticky="nw")
        self.canvas.bind("<Button-1>", self.start_stroke)
        self.canvas.bind("<B1-Motion>", self.extend_stroke)

        sidebar = tk.Frame(panel, bg=BACKGROUND)
        sidebar.grid(row=0, column=1, padx=(PANEL_GAP, 0), sticky="n")
        self.result_panel = self.make_panel(sidebar, RESULT_SIZE)
        self.result_panel.grid(row=0, column=0)
        tk.Label(
            self.result_panel, textvariable=self.result, bg=SURFACE, fg=TEXT,
            font=("TkFixedFont", 75, "bold"),
        ).place(relx=0.5, rely=0.5, anchor="center")

        self.score_panel = self.make_panel(sidebar, PERCENT_SIZE)
        self.score_panel.grid(row=1, column=0, pady=(PANEL_GAP, 0))
        self.ranking = tk.Frame(self.score_panel, bg=SURFACE)
        self.ranking.place(relx=0.5, rely=0.5, anchor="center")
        self.score_rows = []
        for position, color in enumerate(BAR_COLORS):
            symbol = tk.Label(
                self.ranking, bg=SURFACE, fg=TEXT, width=9, anchor="w",
                font=("TkDefaultFont", 11),
            )
            symbol.grid(row=position, column=0, pady=1)
            bar = tk.Canvas(self.ranking, width=BAR_WIDTH, height=8, bg=TRACK, bd=0, highlightthickness=0)
            bar.grid(row=position, column=1, padx=(5, 6))
            fill = bar.create_rectangle(0, 0, 0, 8, fill=color, width=0)
            percentage = tk.Label(
                self.ranking, bg=SURFACE, fg=TEXT, width=6, anchor="e",
                font=("TkDefaultFont", 11),
            )
            percentage.grid(row=position, column=2)
            self.score_rows.append((symbol, bar, fill, percentage))
        self.ranking.place_forget()

        buttons = tk.Frame(panel, bg=BACKGROUND)
        buttons.grid(row=1, column=0, pady=(PANEL_GAP, 0), sticky="ew")
        buttons.columnconfigure((0, 1, 2), weight=1)
        ttk.Button(buttons, text="Распознать", command=self.recognize).grid(
            row=0, column=0, sticky="nsew",
        )
        ttk.Button(buttons, text="Очистить", command=self.clear).grid(
            row=0, column=1, padx=(8, 0), sticky="nsew",
        )
        menu = ttk.Combobox(
            buttons, values=PREDICTION_MODES, textvariable=self.mode, state="readonly", width=11,
        )
        menu.grid(row=0, column=2, padx=(8, 0), sticky="nsew")
        menu.bind("<<ComboboxSelected>>", self.show_predictions)

        root.bind("<Return>", lambda event: self.recognize())
        root.bind("<Escape>", lambda event: self.clear())

    @staticmethod
    def make_panel(parent, height):
        return tk.Frame(
            parent, width=RESULT_SIZE, height=height, bg=SURFACE,
            highlightthickness=1, highlightbackground=BORDER,
        )

    def start_stroke(self, event):
        self.reset_result()
        self.last_point = (event.x, event.y)
        self.draw_dot(event.x, event.y)

    def draw_dot(self, x, y):
        radius = BRUSH_SIZE // 2
        bounds = (x - radius, y - radius, x + radius, y + radius)
        self.canvas.create_oval(*bounds, fill="black", outline="")
        self.pen.ellipse(bounds, fill="black")

    def extend_stroke(self, event):
        x, y = event.x, event.y
        self.canvas.create_line(*self.last_point, x, y, width=BRUSH_SIZE, capstyle="round")
        self.pen.line((self.last_point, (x, y)), fill="black", width=BRUSH_SIZE)
        self.draw_dot(x, y)
        self.last_point = (x, y)

    def reset_result(self):
        self.scores = None
        self.result.set("")
        self.ranking.place_forget()

    def clear(self):
        self.canvas.delete("all")
        self.pen.rectangle((0, 0, DRAW_SIZE, DRAW_SIZE), fill="white")
        self.last_point = None
        self.reset_result()

    def recognize(self):
        try:
            pixels = prepare_image(self.image)
        except ValueError:
            self.reset_result()
            return

        self.scores = self.model(pixels[None, ..., None], training=False).numpy()[0]
        self.show_predictions()

    def show_predictions(self, event=None):
        if self.scores is None:
            return

        predictions = rank_predictions(self.scores, self.mode.get())
        winner = predictions[0][0]
        self.result.set(winner)
        for (character, score), (label, bar, fill, percentage) in zip(predictions, self.score_rows, strict=True):
            label.configure(text=f"{symbol_type(character)} {character}")
            bar.coords(fill, 0, 0, BAR_WIDTH * score, 8)
            percentage.configure(text=format_score(score))
        self.ranking.place(relx=0.5, rely=0.5, anchor="center")


def main():
    root = tk.Tk()
    if not MODEL_PATH.is_file():
        root.withdraw()
        messagebox.showerror("Файл модели", "Помести model.keras в одну папку с app.py.")
        root.destroy()
        return
    model = keras.models.load_model(MODEL_PATH, compile=False)
    if model.output_shape[-1] != len(CLASSES):
        root.withdraw()
        messagebox.showerror("Файл модели", f"Для программы нужна модель на {len(CLASSES)} символов.")
        root.destroy()
        return
    DrawingApp(root, model)
    root.mainloop()


if __name__ == "__main__":
    main()
