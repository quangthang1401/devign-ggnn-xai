"""Verify and install the optional Devign GGNN release archive, offline."""

import argparse
import hashlib
from pathlib import Path
import tempfile
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent


def install(path):
    destination = ROOT / 'assets'
    if destination.exists():
        raise FileExistsError(f'Existing directory: {destination}. Keep it or move it before installing.')
    expected = (ROOT / 'assets.sha256').read_text(encoding='ascii').split()[0]
    with path.open('rb') as source:
        if hashlib.file_digest(source, 'sha256').hexdigest() != expected:
            raise ValueError('Wrong assets version or incomplete download. Check assets.sha256.')
        source.seek(0)
        with ZipFile(source) as archive, tempfile.TemporaryDirectory(dir=ROOT) as temp:
            archive.extractall(temp)
            assets = Path(temp) / 'assets'
            for name in ('test_GGNNinput.json.gz', 'word2vec.model', 'word2vec.model.syn1neg.npy',
                         'word2vec.model.wv.vectors.npy'):
                if not (assets / 'graphs' / name).is_file():
                    raise FileNotFoundError(name)
            assets.rename(destination)
    print(f'Installed in {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, nargs='?', default=ROOT / 'devign-ggnn-xai-assets.zip')
    install(parser.parse_args().archive)
