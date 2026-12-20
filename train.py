import json
import numpy as np

from recognition import Alphabet, PIXELS, ROOT

HIDDEN = 64
BATCH = 128
CLEAN_EPOCHS = 150
NOISY_EPOCHS = 24
COPIES = 64
SEED = 2026


def save(name, alphabet, parameters):
    w_hidden, b_hidden, w_out, b_out = parameters
    data = {
        'alphabet_sha256': alphabet.fingerprint,
        'labels': list(alphabet.templates),
        'hidden_weights': w_hidden.T.round(8).tolist(),
        'hidden_bias': b_hidden.round(8).tolist(),
        'output_weights': w_out.T.round(8).tolist(),
        'output_bias': b_out.round(8).tolist(),
    }
    (ROOT / name).write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')


def forward(x, parameters):
    w_hidden, b_hidden, w_out, b_out = parameters
    hidden = 1 / (1 + np.exp(-np.clip(x @ w_hidden + b_hidden, -60, 60)))
    logits = hidden @ w_out + b_out
    return hidden, logits


def train():
    alphabet = Alphabet()
    rng = np.random.default_rng(SEED)
    pixels = np.array([entry.pixels for entry in alphabet.templates.values()], dtype='float32')
    classes = len(pixels)
    labels = np.arange(classes)
    parameters = [
        rng.normal(0, (2 / (PIXELS + HIDDEN)) ** .5, (PIXELS, HIDDEN)).astype('float32'),
        np.zeros(HIDDEN, dtype='float32'),
        rng.normal(0, (2 / (HIDDEN + classes)) ** .5, (HIDDEN, classes)).astype('float32'),
        np.zeros(classes, dtype='float32'),
    ]
    first = [np.zeros_like(p) for p in parameters]
    second = [np.zeros_like(p) for p in parameters]
    step = 0

    def update(x, target, rate):
        nonlocal step
        step += 1
        hidden, logits = forward(x, parameters)
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        loss = float(-np.log(np.maximum(prob[np.arange(len(x)), target], 1e-8)).mean())
        prob[np.arange(len(x)), target] -= 1
        prob /= len(x)
        delta_hidden = (prob @ parameters[2].T) * hidden * (1 - hidden)
        grads = (x.T @ delta_hidden, delta_hidden.sum(axis=0), hidden.T @ prob, prob.sum(axis=0))
        for p, m, v, gradient in zip(parameters, first, second, grads):
            m *= 0.9
            m += 0.1 * gradient
            v *= 0.999
            v += 0.001 * gradient ** 2
            p -= rate * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        return loss

    for _ in range(CLEAN_EPOCHS):
        clean_loss = update(pixels, labels, 0.008)
    save('baseline.json', alphabet, parameters)

    augmented_labels = np.repeat(labels, COPIES + 1)
    originals = pixels[augmented_labels]
    history = []
    for _ in range(NOISY_EPOCHS):
        deviations = rng.uniform(0.05, 0.50, size=(len(originals), 1)).astype('float32')
        deviations[::COPIES + 1] = 0
        distorted = originals + rng.standard_normal(originals.shape, dtype=np.float32) * deviations
        order = rng.permutation(len(distorted))
        loss = []
        for offset in range(0, len(order), BATCH):
            batch = order[offset:offset + BATCH]
            loss.append(update(distorted[batch], augmented_labels[batch], 0.0012))
        history.append(round(float(np.mean(loss)), 6))
    _, clean = forward(pixels, parameters)
    if not np.array_equal(clean.argmax(axis=1), labels):
        raise RuntimeError('Модель не восстановила часть исходных шаблонов.')
    save('model.json', alphabet, parameters)
    result = {
        'seed': SEED, 'clean_epochs': CLEAN_EPOCHS, 'noisy_epochs': NOISY_EPOCHS,
        'hidden_neurons': HIDDEN, 'noisy_copies_per_class_per_epoch': COPIES,
        'loss_after_clean_training': round(clean_loss, 6), 'noisy_loss': history,
        'correct_on_clean': int((clean.argmax(axis=1) == labels).sum()),
    }
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results/training.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'Обучение завершено. Чистые шаблоны распознаны: {result["correct_on_clean"]}/{classes}.')


if __name__ == '__main__':
    train()
