from collections import defaultdict
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from recognition import Alphabet, Recognizer, MAX_SIGMA, REPETITIONS, SIDE, parse_sigma, percentage, write_trials

BACKGROUND = '#e9e9eb'
TEXT = '#25252a'
MUTED = '#52525a'
BORDER = '#bdbdc3'
IMAGE_SCALE = 10
IMAGE_SIZE = SIDE * IMAGE_SCALE


class ImagePanel:
    def __init__(self, parent, title):
        self.frame = tk.Frame(parent, bg=BACKGROUND)
        ttk.Label(self.frame, text=title, style='Image.TLabel', anchor='center').pack(fill='x', pady=(0, 7))
        self.canvas = tk.Canvas(
            self.frame, bg='white', width=IMAGE_SIZE, height=IMAGE_SIZE,
            highlightthickness=1, highlightbackground=BORDER, bd=0,
        )
        self.canvas.pack()
        self.image = None

    def show(self, pixels=None):
        self.canvas.delete('all')
        self.image = None
        if pixels is None:
            return

        colors = []
        for value in pixels:
            shade = round(255 * (1 - max(0.0, min(1.0, value))))
            colors.append(f'#{shade:02x}{shade:02x}{shade:02x}')
        rows = ['{' + ' '.join(colors[start:start + SIDE]) + '}'
                for start in range(0, len(colors), SIDE)]
        bitmap = tk.PhotoImage(master=self.canvas, width=SIDE, height=SIDE)
        bitmap.put(' '.join(rows))
        self.image = bitmap.zoom(IMAGE_SCALE)
        self.canvas.create_image(1, 1, image=self.image, anchor='nw')


class AlphabetApp:
    def __init__(self, root, recognizer):
        self.root = root
        self.recognizer = recognizer
        self.alphabet = recognizer.alphabet
        self.trials = ()
        self.by_entry = {}
        self.noise = tk.StringVar(value='0.20')
        self.verdict = tk.StringVar()
        self.summary = tk.StringVar()

        root.title('Распознавание букв при шуме')
        root.configure(bg=BACKGROUND)
        root.minsize(700, 560)
        style = ttk.Style(root)
        style.configure('TFrame', background=BACKGROUND)
        style.configure('TLabel', background=BACKGROUND, foreground=TEXT)
        family = root.tk.call('font', 'actual', 'TkDefaultFont', '-family')
        style.configure('Image.TLabel', font=(family, 11, 'bold'))
        style.configure('Detail.TLabel', foreground=MUTED)

        frame = ttk.Frame(root, padding=18)
        frame.pack(fill='both', expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(4, weight=1)

        controls = ttk.Frame(frame)
        controls.grid(row=0, column=0, sticky='ew', pady=(0, 15))
        controls.columnconfigure(4, weight=1)
        ttk.Label(controls, text='Символ').grid(row=0, column=0, padx=(0, 8))
        self.selector = ttk.Combobox(
            controls, width=9, state='readonly', values=[entry.title for entry in self.alphabet.entries],
        )
        self.selector.grid(row=0, column=1, padx=(0, 20))
        self.selector.current(0)
        self.selector.bind('<<ComboboxSelected>>', self.show_source)
        ttk.Label(controls, text='Шум σ').grid(row=0, column=2, padx=(0, 8))
        spinner = ttk.Spinbox(
            controls, from_=0, to=MAX_SIGMA, increment=0.01,
            format='%.2f', textvariable=self.noise, width=6,
        )
        spinner.grid(row=0, column=3, padx=(0, 10))
        ttk.Label(controls, text='0–1,00', style='Detail.TLabel').grid(row=0, column=4, sticky='w')
        ttk.Button(controls, text='Распознать', command=self.run_one).grid(row=0, column=5)

        images = ttk.Frame(frame)
        images.grid(row=1, column=0, sticky='ew')
        images.columnconfigure((0, 1, 2), weight=1, uniform='images')
        self.panels = [
            ImagePanel(images, 'Исходный символ'),
            ImagePanel(images, 'Символ с шумом'),
            ImagePanel(images, 'Распознанный символ'),
        ]
        for index, panel in enumerate(self.panels):
            panel.frame.grid(row=0, column=index, padx=4, sticky='n')
        ttk.Label(frame, textvariable=self.verdict).grid(
            row=2, column=0, sticky='w', pady=(10, 12)
        )

        actions = ttk.Frame(frame)
        actions.grid(row=3, column=0, sticky='ew', pady=(0, 8))
        actions.columnconfigure(3, weight=1)
        ttk.Button(actions, text='Выбранный × 10', command=self.run_selected).grid(row=0, column=0)
        ttk.Button(actions, text='5 букв × 10', command=self.run_demo).grid(row=0, column=1, padx=8)
        ttk.Button(actions, text='Дубли × 10', command=self.run_controls).grid(row=0, column=2)
        self.export = ttk.Button(actions, text='Сохранить CSV', command=self.export_results, state='disabled')
        self.export.grid(row=0, column=4)

        self.table = ttk.Treeview(frame, columns=('symbol', 'correct', 'total', 'accuracy'), show='headings', height=5)
        for key, title, width in (
            ('symbol', 'Номер и буква', 180), ('correct', 'Угадал', 120),
            ('total', 'Попыток', 120), ('accuracy', 'Точность', 130),
        ):
            self.table.heading(key, text=title)
            self.table.column(key, width=width, minwidth=80, anchor='center')
        self.table.grid(row=4, column=0, sticky='nsew')
        self.table.bind('<<TreeviewSelect>>', self.show_table_entry)
        ttk.Label(frame, textvariable=self.summary).grid(
            row=5, column=0, sticky='w', pady=(8, 0)
        )
        self.show_source()

    def selected(self):
        return self.alphabet.entries[self.selector.current()]

    def show_source(self, event=None):
        self.panels[0].show(self.selected().pixels)
        self.panels[1].show()
        self.panels[2].show()
        self.verdict.set('')

    def show_trial(self, trial):
        self.panels[0].show(trial.original.pixels)
        self.panels[1].show(trial.noisy)
        self.panels[2].show(trial.prediction.pixels)
        self.verdict.set('Угадал' if trial.correct else 'Не угадал')

    def run(self, entries, repeats):
        try:
            sigma = parse_sigma(self.noise.get())
        except ValueError as error:
            messagebox.showwarning('Уровень шума', str(error), parent=self.root)
            return
        self.noise.set(f'{sigma:.2f}')
        self.trials = self.recognizer.series(entries, sigma, repeats)
        groups = defaultdict(list)
        for trial in self.trials:
            groups[trial.original.number].append(trial)
        self.by_entry = groups
        self.table.delete(*self.table.get_children())
        for number, trials in groups.items():
            total = len(trials)
            correct = sum(trial.correct for trial in trials)
            self.table.insert('', 'end', iid=str(number),
                              values=(trials[0].original.title, correct, total, percentage(correct, total)))
        correct = sum(trial.correct for trial in self.trials)
        total = len(self.trials)
        self.summary.set(f'Точность {percentage(correct, total)} ({correct} из {total})')
        self.export.state(['!disabled'])
        self.table.selection_set(str(entries[0].number))
        self.show_table_entry()

    def show_table_entry(self, event=None):
        selection = self.table.selection()
        if selection:
            trial = self.by_entry[int(selection[0])][-1]
            self.selector.current(trial.original.number - 1)
            self.show_trial(trial)

    def run_one(self):
        self.run((self.selected(),), 1)

    def run_selected(self):
        self.run((self.selected(),), REPETITIONS)

    def run_demo(self):
        self.run(self.alphabet.demo, REPETITIONS)

    def run_controls(self):
        self.run(self.alphabet.controls, REPETITIONS)

    def export_results(self):
        target = filedialog.asksaveasfilename(
            parent=self.root, defaultextension='.csv', initialfile='результаты.csv',
            filetypes=[('CSV', '*.csv')],
        )
        if target:
            try:
                write_trials(Path(target), self.trials)
            except OSError as error:
                messagebox.showerror('Сохранение результатов', str(error), parent=self.root)


def main():
    root = tk.Tk()
    try:
        recognizer = Recognizer(Alphabet())
    except (OSError, ValueError, KeyError) as error:
        root.withdraw()
        messagebox.showerror('Ошибка загрузки', str(error), parent=root)
        root.destroy()
        return
    AlphabetApp(root, recognizer)
    root.mainloop()


if __name__ == '__main__':
    main()
