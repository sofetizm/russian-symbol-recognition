import numpy as np
from PIL import Image, ImageOps

UPPERCASE = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
SIGNS = ".,#!?:%"
CLASSES = UPPERCASE + SIGNS
CLASS_INDEX = {character: idx for idx, character in enumerate(CLASSES)}
IMAGE_SIZE = 28


def prepare_image(image):
    rgba = image.convert("RGBA")
    alpha = rgba.getchannel("A")
    if alpha.getextrema()[0] < 255:
        rgba = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)

    pixels = np.asarray(rgba.convert("L"))
    edge = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    ink = 255 - pixels if np.median(edge) >= 128 else pixels
    foreground = Image.fromarray((ink > 44).astype("uint8"))
    box = foreground.getbbox()
    if box is None:
        raise ValueError("На изображении нет видимого штриха.")

    symbol = Image.fromarray(ink).crop(box)
    symbol = ImageOps.contain(symbol, (22, 22), Image.Resampling.LANCZOS)
    result = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE))
    result.paste(symbol, ((IMAGE_SIZE - symbol.width) // 2, (IMAGE_SIZE - symbol.height) // 2))
    return np.asarray(result, dtype="uint8")


PREDICTION_MODES = ("Все символы", "Буквы", "Знаки")


def symbol_type(character):
    return "Буква" if character in UPPERCASE else "Знак"


def rank_predictions(scores, mode=PREDICTION_MODES[0]):
    all_symbols, letters, signs = PREDICTION_MODES
    groups = {all_symbols: CLASSES, letters: UPPERCASE, signs: SIGNS}
    candidates = [(character, float(scores[CLASS_INDEX[character]])) for character in groups[mode]]
    return sorted(candidates, key=lambda candidate: candidate[1], reverse=True)[:3]


def format_score(score):
    return f"{score:.1%}".replace(".", ",")
