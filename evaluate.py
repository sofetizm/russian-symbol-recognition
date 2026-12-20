from argparse import ArgumentParser
import json
from pathlib import Path

from recognition import Alphabet, LEVELS, Recognizer, ROOT, percentage, write_trials


def measure(alphabet, folder, full_alphabet):
    folder.mkdir(parents=True, exist_ok=True)
    model = Recognizer(alphabet)
    baseline = Recognizer(alphabet, 'baseline.json')
    sample = alphabet.entries if full_alphabet else alphabet.demo
    trials = tuple(trial for noise in LEVELS for trial in model.series(sample, float(noise)))
    reference = tuple(baseline.classify(trial.noisy) for trial in trials)
    write_trials(folder / 'experiment.csv', trials, reference)
    groups = []
    for noise in LEVELS:
        by_level = [(trial, answer) for trial, answer in zip(trials, reference) if trial.sigma == float(noise)]
        total = len(by_level)
        before = sum(trial.original.pixels == answer.pixels for trial, answer in by_level)
        after = sum(trial.correct for trial, _ in by_level)
        by_letter = [
            {'entry': entry.number, 'letter': entry.label,
             'correct': sum(trial.correct for trial, _ in by_level if trial.original.number == entry.number),
             'total': sum(trial.original.number == entry.number for trial, _ in by_level)}
            for entry in sample
        ]
        groups.append({'sigma': float(noise), 'correct': after, 'baseline': before,
                       'total': total, 'symbols': by_letter})
        print(f'σ {noise}   {after}/{total}   {percentage(after, total)}')

    control_sigma = 0.30
    controls = model.series(alphabet.controls, control_sigma)
    write_trials(folder / 'duplicates.csv', controls)
    summary = {
        'levels': groups,
        'duplicates': [{
            'entry': entry.number, 'letter': entry.label,
            'sigma': control_sigma,
            'correct': sum(trial.correct for trial in controls if trial.original.number == entry.number),
            'total': sum(trial.original.number == entry.number for trial in controls),
        } for entry in alphabet.controls],
    }
    (folder / 'experiment.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = ArgumentParser(description='Серия проверок с новыми реализациями шума')
    parser.add_argument('--all', action='store_true', help='проверить все 47 записей')
    parser.add_argument('--output', type=Path, default=ROOT / 'new-results', help='папка результатов')
    args = parser.parse_args()
    measure(Alphabet(), args.output, args.all)
