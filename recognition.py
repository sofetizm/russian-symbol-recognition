from collections import Counter
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from math import exp
from pathlib import Path
import random
from statistics import pstdev

ROOT = Path(__file__).resolve().parent
SIDE = 20
PIXELS = SIDE ** 2
REPETITIONS = 10
DEMO_LETTERS = 'АДЁОЖ'
LEVELS = ('0.00', '0.10', '0.20', '0.30', '0.40', '0.50', '0.75', '1.00')
MAX_SIGMA = 1.0


@dataclass(frozen=True)
class Symbol:
    number: int
    label: str
    pixels: tuple[int, ...]

    @property
    def title(self):
        return f'{self.number:02d}   {self.label}'


class Alphabet:
    def __init__(self):
        raw = (ROOT / 'alphabet.csv').read_bytes()
        self.fingerprint = sha256(raw).hexdigest()
        rows = csv.DictReader(raw.decode('utf-8').splitlines())
        self.entries = tuple(
            Symbol(int(row['entry']), row['letter'], tuple(map(int, row['pixels'])))
            for row in rows
        )
        self.templates = {}
        for index, entry in enumerate(self.entries, 1):
            if (entry.number != index or len(entry.label) != 1
                    or len(entry.pixels) != PIXELS or not set(entry.pixels) <= {0, 1}):
                raise ValueError(f'Некорректная запись базы № {index}.')
            canonical = self.templates.setdefault(entry.label, entry)
            if canonical.pixels != entry.pixels:
                raise ValueError(f'У буквы «{entry.label}» несколько разных шаблонов.')

        groups = Counter(entry.pixels for entry in self.entries)
        if len(self.entries) != 47 or len(self.templates) != 45 or sorted(groups.values()) != [1] * 44 + [3]:
            raise ValueError('Ожидаются 47 записей, включая ровно три одинаковых.')
        self.controls = tuple(entry for entry in self.entries if groups[entry.pixels] == 3)
        self.demo = tuple(self.templates[label] for label in DEMO_LETTERS)


def parse_sigma(value):
    try:
        sigma = Decimal(value.strip().replace(',', '.'))
    except InvalidOperation:
        raise ValueError('Введите уровень шума числом от 0 до 1,00.') from None
    if not sigma.is_finite() or not 0 <= sigma <= Decimal(str(MAX_SIGMA)):
        raise ValueError('Допустимый уровень шума от 0 до 1,00.')
    rounded = sigma.quantize(Decimal('0.01'))
    if rounded != sigma:
        raise ValueError('Укажите уровень шума с шагом 0,01.')
    return float(rounded)


def sigmoid(value):
    value = max(-60.0, min(60.0, value))
    return 1.0 / (1.0 + exp(-value))


def decimal_text(value, precision=2):
    return f'{value:.{precision}f}'.replace('.', ',')


def percentage(correct, total):
    return decimal_text(100 * correct / total, precision=1).removesuffix(',0') + ' %'


@dataclass(frozen=True)
class Trial:
    original: Symbol
    noisy: tuple[float, ...]
    prediction: Symbol
    sigma: float
    measured_sigma: float
    differences: int

    @property
    def correct(self):
        return self.differences == 0


class Recognizer:
    def __init__(self, alphabet, filename='model.json'):
        self.alphabet = alphabet
        data = json.loads((ROOT / filename).read_text(encoding='utf-8'))
        self.labels = tuple(data['labels'])
        self.hidden_weights = data['hidden_weights']
        self.hidden_bias = data['hidden_bias']
        self.output_weights = data['output_weights']
        self.output_bias = data['output_bias']
        hidden_count = len(self.hidden_bias)
        class_count = len(self.labels)
        if (data['alphabet_sha256'] != alphabet.fingerprint
                or self.labels != tuple(alphabet.templates)
                or len(self.hidden_weights) != hidden_count
                or any(len(row) != PIXELS for row in self.hidden_weights)
                or len(self.output_weights) != class_count
                or any(len(row) != hidden_count for row in self.output_weights)
                or len(self.output_bias) != class_count):
            raise ValueError('Файл весов не соответствует базе символов.')
        self.random = random.Random()

    def classify(self, noisy):
        hidden = tuple(
            sigmoid(bias + sum(weight * pixel for weight, pixel in zip(row, noisy)))
            for row, bias in zip(self.hidden_weights, self.hidden_bias)
        )
        scores = [
            bias + sum(w * x for w, x in zip(row, hidden))
            for row, bias in zip(self.output_weights, self.output_bias)
        ]
        index = max(range(len(scores)), key=scores.__getitem__)
        return self.alphabet.templates[self.labels[index]]

    def run(self, entry, sigma):
        noise = tuple(self.random.gauss(0.0, sigma) for _ in range(PIXELS))
        noisy = tuple(pixel + deviation for pixel, deviation in zip(entry.pixels, noise))
        prediction = self.classify(noisy)
        different = sum(a != b for a, b in zip(entry.pixels, prediction.pixels))
        return Trial(entry, noisy, prediction, sigma, pstdev(noise), different)

    def series(self, entries, sigma, repeats=REPETITIONS):
        return tuple(self.run(entry, sigma) for entry in entries for _ in range(repeats))


def write_trials(path, trials, references=None):
    if references is not None and len(references) != len(trials):
        raise ValueError('Требуется по одному контрольному ответу на попытку.')
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file, delimiter=';')
        columns = ['Попытка', 'Номер записи', 'Буква', 'Заданный шум σ', 'Измеренный шум σ',
                   'Ответ', 'Различающихся пикселей', 'Угадал', 'Зашумлённый вектор']
        if references is not None:
            columns += ['Ответ сети без дообучения', 'Угадал до дообучения']
        writer.writerow(columns)
        for number, result in enumerate(trials, 1):
            row = [number, result.original.number, result.original.label, decimal_text(result.sigma),
                   decimal_text(result.measured_sigma, 4), result.prediction.label,
                   result.differences, int(result.correct),
                   ' '.join(f'{value:.7f}' for value in result.noisy)]
            if references is not None:
                reference = references[number - 1]
                row += [reference.label, int(reference.pixels == result.original.pixels)]
            writer.writerow(row)
