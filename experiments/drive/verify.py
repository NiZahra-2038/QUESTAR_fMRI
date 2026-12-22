"""Check every archived model without deserialization. Optionally restore into a new directory."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent

def digest(data):
    return hashlib.sha256(data).hexdigest()

def require(ok, message):
    if not ok:
        raise ValueError(message)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restore', type=Path, help='new QRS_fMRI_Colab_Results directory')
    dest = parser.parse_args().restore
    if dest:
        dest.mkdir(parents=True, exist_ok=False)
    verified = {}
    for folder in sorted((ROOT / 'checkpoints').iterdir()):
        expected = {name: sha for sha, name in (line.split('  ', 1) for line in
                    (folder / 'sha256.txt').read_text().splitlines())}
        for archive in sorted(folder.glob('*.zip')):
            with ZipFile(archive) as z:
                for entry in z.infolist():
                    name = entry.filename
                    require(name in expected and Path(name).parent in (Path('models'), Path('utility_records'))
                            and chr(92) not in name and ':' not in name, name)
                    data = z.read(entry)
                    sha = digest(data)
                    require(sha == expected.pop(name), name)
                    key = Path(folder.name) / name
                    verified[key] = sha
                    if dest:
                        (dest / key).parent.mkdir(exist_ok=True, parents=True)
                        with (dest / key).open('xb') as output:
                            output.write(data)
        require(not expected, f'Missing files in {folder.name}: {list(expected)}')
    reports = ROOT / 'v23_8_final_recognition_validation' / 'reports'
    freeze = (reports / 'recognition_freeze.json').read_bytes()
    require(digest(freeze) == json.loads((reports / 'summary.json').read_bytes())['freeze_sha256'], 'freeze')
    records = json.loads(freeze)['outer_checkpoints']
    require(len({(r['fold'], r['seed']) for r in records}) == len(records) == 60, 'folds')
    utility = json.loads(freeze)['utility_records']
    require(len({r['fold'] for r in utility}) == len(utility) == 20, 'utility folds')
    for record in records + utility:
        key = Path(*Path(record['path']).parts[-3:])
        require(verified.get(key) == record['sha256'], str(key))
    print(f'Verified {len(verified)} archived files including 60 frozen outer checkpoints and 20 utility records.')

if __name__ == '__main__':
    main()
