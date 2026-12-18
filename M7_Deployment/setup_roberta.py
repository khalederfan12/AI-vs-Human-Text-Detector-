"""Stage M5's saved base, matching tokenizer, validation winners and report evidence."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--m5-dir', type=Path, required=True, help='M5 outputs folder containing selected_models.json')
    src = parser.parse_args().m5_dir
    if not (src/'selected_models.json').is_file() and (src/'outputs'/'selected_models.json').is_file():
        src = src/'outputs'
    dst = ROOT/'artifacts'/'m5_roberta'
    selected = json.loads((src/'selected_models.json').read_text())
    manifest_file = ROOT/'models.json'
    manifest = json.loads(manifest_file.read_text())
    for folder in ('base_encoder', 'tokenizer'):
        shutil.copytree(src/folder, dst/folder, dirs_exist_ok=True)
    (dst/'best').mkdir(parents=True, exist_ok=True)
    validation_file = ROOT/'validation_selection.csv'
    fields = ['model','variant','selection_metric','validation_score','selected_epoch','experiment']
    old = list(csv.DictReader(validation_file.open(encoding='utf-8'))) if validation_file.is_file() else []
    validation = [row for row in old if row['model'] != 'RoBERTa']
    for variant in ('raw','preprocessed'):
        chosen = selected[variant]
        expected = f'best/roberta_{variant}.pt'
        if chosen['checkpoint'].replace('\\','/') != expected:
            raise ValueError('Unexpected selected checkpoint path')
        shutil.copy2(src/expected,dst/expected)
        config = next(m for m in manifest['models'] if m['id'] == f'roberta_{variant}')
        config.clear()
        config.update(id=f'roberta_{variant}', architecture='RoBERTa', variant=variant, enabled=True, format='m5_roberta_delta', checkpoint=f'artifacts/m5_roberta/{expected}', base_encoder='artifacts/m5_roberta/base_encoder', tokenizer_path='artifacts/m5_roberta/tokenizer', max_length=128, threshold=0.5, run_id=chosen['run_id'], epoch=chosen['epoch'])
        validation.append(dict(model='RoBERTa',variant=variant,selection_metric='accuracy',validation_score=chosen['best_val_accuracy'],selected_epoch=chosen['epoch'],experiment=chosen['run_id']))
    with validation_file.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(validation)
    fields = ['model','variant','threshold','accuracy','precision','recall','specificity','f1','inference_ms']
    with (src/'roberta_test_results.csv').open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    with (ROOT/'m5_reported_test.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for row in rows:
            if row['run_id'] != selected[row['variant']]['run_id']:
                raise ValueError('M5 test row does not match validation winner')
            writer.writerow({**{key:row[key] for key in fields if key!='inference_ms'},'inference_ms':row['inference_ms_per_text']})
    for path in (src/'figures').glob('*.png'):
        shutil.copy2(path, ROOT/'figures'/f'roberta_{path.name}')
    with (ROOT/'verified_roberta_hashes.txt').open('w',encoding='utf-8') as f:
        for path in sorted(dst.rglob('*')):
            if path.is_file():
                with path.open('rb') as inp: digest=hashlib.file_digest(inp,'sha256').hexdigest()
                print(digest, path.relative_to(dst).as_posix(), file=f)
    manifest_file.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('M5 RoBERTa raw/preprocessed staged; run check_models.py --smoke')

if __name__=='__main__': main()

