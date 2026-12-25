"""Prepare split GGNN input from a function dataset or existing graph JSON."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from sklearn.model_selection import train_test_split


PARTS = ('train', 'valid', 'test')


def read_json(path):
    with path.open(encoding='utf-8-sig') as fp:
        rows = json.load(fp)
    if not isinstance(rows, list):
        raise ValueError(f'Expected a JSON array in {path}')
    return rows


def write_json(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fp:
        json.dump(rows, fp, allow_nan=False)


def binary_label(value):
    if value in (0, 1, '0', '1'):
        return int(value)
    raise ValueError(f'Expected binary vulnerability label, got {value!r}')


def split_rows(rows, labels, seed):
    train, held_out, _, held_labels = train_test_split(
        rows, labels, test_size=0.2, random_state=seed, stratify=labels,
    )
    valid, test = train_test_split(held_out, test_size=0.5, random_state=seed, stratify=held_labels)
    return dict(zip(PARTS, (train, valid, test)))


def unique_code(rows, code_key, label_key, conflicting_labels='error'):
    unique = {}
    conflicts = set()
    for row in rows:
        code = row[code_key].strip()
        label = binary_label(row[label_key])
        if not code:
            raise ValueError('Dataset contains an empty function')
        digest = hashlib.sha256(code.encode('utf-8')).hexdigest()
        if digest in unique:
            if unique[digest]['label'] != label:
                if conflicting_labels == 'error':
                    raise ValueError(f'Conflicting labels for duplicate function {digest}')
                conflicts.add(digest)
            continue
        entry = {'id': digest, 'code': code, 'label': label}
        entry.update({key: row[key] for key in ('project', 'commit_id') if key in row})
        unique[digest] = entry
    if conflicts:
        print(f'Excluded {len(conflicts)} source groups with conflicting labels')
    return [entry for digest, entry in unique.items() if digest not in conflicts]


def export_sources(args):
    rows = read_json(args.dataset)
    functions = unique_code(rows, args.code_key, args.label_key, args.conflicting_labels)
    unique_count = len(functions)
    if args.max_functions is not None and args.max_functions < unique_count:
        functions, _ = train_test_split(functions, train_size=args.max_functions,
                                        random_state=args.seed, stratify=[row['label'] for row in functions])
    splits = split_rows(functions, [row['label'] for row in functions], args.seed)
    raw_dir = args.work_dir / 'raw_code'
    raw_dir.mkdir(parents=True, exist_ok=False)
    manifest = []
    for part, entries in splits.items():
        for entry in entries:
            name = f"{entry['id']}_{entry['label']}.c"
            (raw_dir / name).write_text(entry['code'] + '\n', encoding='utf-8')
            record = {key: value for key, value in entry.items() if key != 'code'}
            manifest.append(dict(record, file_name=name, part=part))
    write_json(args.work_dir / 'manifest.json', manifest)
    print(f'Exported {len(manifest)} unique functions ({len(rows) - unique_count} excluded before sampling)')
    print({part: len(splits[part]) for part in PARTS})


def parse_sources(args):
    joern = args.joern.resolve()
    jars = [joern / 'projects/extensions/joern-fuzzyc/build/libs/joern-fuzzyc.jar',
            joern / 'projects/extensions/jpanlib/build/libs/jpanlib.jar']
    libraries = [path for path in (joern / 'projects/octopus/lib',
                                   joern / 'projects/extensions/joern-fuzzyc/lib') if path.is_dir()]
    if not all(path.is_file() for path in jars) or not libraries:
        raise FileNotFoundError('Build the bundled Joern first with its build.sh (gradle deploy -x test)')
    raw_dir = args.work_dir.resolve() / 'raw_code'
    if not raw_dir.is_dir():
        raise FileNotFoundError('Export the source functions first')
    if args.batch_size <= 0:
        raise ValueError('Joern parser batch size must be positive')
    sources = sorted(raw_dir.glob('*.c'))
    if not sources:
        raise ValueError('No C files to parse')
    classpath = os.pathsep.join([str(path) for path in jars] + [str(path / '*') for path in libraries])
    java = shutil.which(args.java)
    if java is None:
        raise FileNotFoundError(f'Java executable not found: {args.java}')
    command = [java, '-Dfile.encoding=UTF-8', '-cp', classpath, 'tools.parser.ParserMain',
               '-outformat', 'csv', '-outdir', 'parsed', 'raw_code']
    parsed = args.work_dir.resolve() / 'parsed'
    parsed.mkdir(exist_ok=False)
    failures = []
    completed = 0
    for start in range(0, len(sources), args.batch_size):
        completed += parse_batch(command, sources[start:start + args.batch_size], parsed, failures)
        print(f'Joern processed {min(start + args.batch_size, len(sources))}/{len(sources)} functions; '
              f'{completed} CSV pairs available, {len(failures)} failures', flush=True)
    write_json(args.work_dir / 'parse_failures.json', failures)
    if completed == 0:
        raise ValueError('Joern produced no usable CSV pairs')


def parse_batch(command, sources, parsed, failures):
    """Bisect a failed parser batch so only functions that fail alone are excluded."""
    with TemporaryDirectory(prefix='joern-batch-', dir=parsed.parent) as directory:
        staging = Path(directory)
        raw = staging / 'raw_code'
        raw.mkdir()
        for source in sources:
            try:
                os.link(source, raw / source.name)
            except OSError:
                shutil.copyfile(source, raw / source.name)
        result = subprocess.run(command, cwd=staging, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        lines = result.stdout.splitlines()
        if result.returncode == 0:
            completed = 0
            for source in sources:
                graph_dir = staging / 'parsed' / 'raw_code' / source.name
                if (graph_dir / 'nodes.csv').is_file() and (graph_dir / 'edges.csv').is_file():
                    graph_dir.rename(parsed / source.name)
                    completed += 1
                else:
                    failures.append({'file_name': source.name, 'reason': 'missing Joern CSV'})
            return completed

        visited = any(line.replace('\\', '/').startswith('raw_code/') for line in lines)
        infrastructure_error = any(message in result.stdout for message in (
            'No space left on device', 'OutOfMemoryError', 'Could not reserve enough space',
            'NoClassDefFoundError', 'ClassNotFoundException', 'Permission denied',
        ))
        error = '\n'.join(lines[-25:])
        if not visited or infrastructure_error:
            raise RuntimeError(f'Joern parser environment failed (exit {result.returncode}):\n{error}')
        if len(sources) == 1:
            failures.append({'file_name': sources[0].name, 'reason': 'Joern parser exception', 'error': error})
            print(f'Joern excluded {sources[0].name}: parser exit {result.returncode}', flush=True)
            return 0

    # The failed attempt is discarded before retrying. Its partially written CSVs are never used.
    print(f'Joern retrying failed batch of {len(sources)} functions in smaller groups', flush=True)
    middle = len(sources) // 2
    return parse_batch(command, sources[:middle], parsed, failures) + parse_batch(
        command, sources[middle:], parsed, failures)


class TrainingNodeCorpus:
    def __init__(self, paths):
        self.paths = paths

    def __iter__(self):
        from nltk import word_tokenize

        for path in self.paths:
            with path.open(encoding='utf-8', newline='') as fp:
                for node in csv.DictReader(fp, delimiter='\t'):
                    if node['type'] != 'File':
                        tokens = word_tokenize(node['code'].strip(), preserve_line=True)
                        if tokens:
                            yield tokens


def save_splits(output_dir, splits):
    for part, rows in splits.items():
        if {row['targets'][0][0] for row in rows} != {0, 1}:
            raise ValueError(f'{part} graph data must contain both classes after filtering')
    for part, rows in splits.items():
        write_json(output_dir / f'{part}_GGNNinput.json', rows)


def build_graphs(args):
    from gensim.models import Word2Vec
    from data_processing.create_ggnn_data import edgeType_full, inputGeneration

    # Joern can store entire function bodies in a single CSV field.
    csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
    manifest = read_json(args.work_dir / 'manifest.json')
    parsed = args.parsed_dir or args.work_dir / 'parsed'
    if not parsed.is_dir():
        raise FileNotFoundError(f'Missing Joern output directory {parsed}')
    parsed_files = {}
    parse_failure_path = args.work_dir / 'parse_failures.json'
    parse_failures = {entry['file_name']: entry['reason'] for entry in read_json(parse_failure_path)} if parse_failure_path.is_file() else {}
    for path in parsed.rglob('nodes.csv'):
        if path.parent.name in parsed_files:
            raise ValueError(f'Ambiguous parsed file name {path.parent.name}')
        if (path.parent / 'edges.csv').is_file():
            parsed_files[path.parent.name] = path
    training_paths = [parsed_files[entry['file_name']] for entry in manifest
                      if entry['part'] == 'train' and entry['file_name'] in parsed_files]
    if not training_paths:
        raise ValueError('No parsed training functions found')
    if args.wv_epochs <= 0:
        raise ValueError('Word2Vec epochs must be positive')
    model = Word2Vec(sentences=TrainingNodeCorpus(training_paths), vector_size=100,
                     min_count=1, workers=1, seed=args.seed, epochs=args.wv_epochs)
    counts = {part: 0 for part in PARTS}
    labels = {part: Counter() for part in PARTS}
    unknown_types = Counter()
    skipped = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Stream individual graphs so large datasets do not occupy memory as nested Python lists.
    with TemporaryDirectory(dir=args.output_dir) as temporary_dir:
        staging = Path(temporary_dir)
        paths = {part: staging / f'{part}_GGNNinput.json' for part in PARTS}
        with ExitStack() as stack:
            files = {part: stack.enter_context(path.open('w', encoding='utf-8')) for part, path in paths.items()}
            for fp in files.values():
                fp.write('[')
            for index, entry in enumerate(manifest, 1):
                if index % 1000 == 0:
                    print(f'Generated graphs for {index}/{len(manifest)} functions', flush=True)
                path = parsed_files.get(entry['file_name'])
                if path is None:
                    skipped.append(dict(entry, reason=parse_failures.get(entry['file_name'], 'missing Joern CSV')))
                    continue
                graph = inputGeneration(path, path.parent / 'edges.csv', entry['label'], model, edgeType_full)
                if graph is None:
                    skipped.append(dict(entry, reason='empty, edgeless or >=500 nodes'))
                    continue
                graph.update({key: entry[key] for key in ('id', 'file_name', 'project', 'commit_id') if key in entry})
                part = entry['part']
                if counts[part]:
                    files[part].write(',')
                json.dump(graph, files[part], allow_nan=False, separators=(',', ':'))
                counts[part] += 1
                labels[part][entry['label']] += 1
                unknown_types.update(graph.get('unknown_node_types', {}))
            for fp in files.values():
                fp.write(']')
        write_json(args.output_dir / 'skipped_graphs.json', skipped)
        for part in PARTS:
            if set(labels[part]) != {0, 1}:
                raise ValueError(f'{part} graph data must contain both classes after filtering')
        model.save(str(staging / 'word2vec.model'))
        for path in staging.iterdir():
            path.replace(args.output_dir / path.name)
    write_json(args.output_dir / 'preprocessing_summary.json', {
        'input_functions': len(manifest), 'graph_counts': counts, 'class_counts': labels,
        'skipped': len(skipped), 'skipped_reasons': Counter(entry['reason'] for entry in skipped),
        'unknown_node_types': unknown_types,
    })
    print(counts, 'skipped:', len(skipped))


def split_graphs(args):
    graphs = []
    seen = {}
    for path in args.inputs:
        for row in read_json(path):
            graph = row.get(args.graph_kind) if args.graph_kind in row else row
            if graph is None:
                continue
            label = binary_label(graph['targets'][0][0])
            code = row.get('code')
            # Prefer source-code identity when it is available; otherwise use the serialized graph.
            identity = json.dumps([graph['node_features'], graph['graph']], sort_keys=True) if code is None else code.strip()
            digest = hashlib.sha256(identity.encode('utf-8')).hexdigest()
            if digest in seen:
                if seen[digest] != label:
                    raise ValueError(f'Conflicting labels for duplicate graph in {path}')
                continue
            seen[digest] = label
            graph = dict(graph, id=digest, targets=[[label]])
            if 'file_name' in row:
                graph['file_name'] = row['file_name']
            graphs.append(graph)
    splits = split_rows(graphs, [graph['targets'][0][0] for graph in graphs], args.seed)
    save_splits(args.output_dir, splits)
    print({part: len(splits[part]) for part in PARTS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export', help='Split labeled functions and write C files')
    export.add_argument('--dataset', type=Path, required=True)
    export.add_argument('--work-dir', type=Path, required=True)
    export.add_argument('--code-key', default='func')
    export.add_argument('--label-key', default='target')
    export.add_argument('--conflicting-labels', choices=['error', 'drop'], default='error')
    export.add_argument('--max-functions', type=int, help='Optional stratified subset for a smoke test')
    export.add_argument('--seed', type=int, default=1000)
    export.set_defaults(run=export_sources)
    parse = commands.add_parser('parse', help='Run the built Joern parser')
    parse.add_argument('--work-dir', type=Path, required=True)
    parse.add_argument('--joern', type=Path, default=Path('code-slicer/joern'))
    parse.add_argument('--java', default='java')
    parse.add_argument('--batch-size', type=int, default=1000)
    parse.set_defaults(run=parse_sources)
    graphs = commands.add_parser('graphs', help='Train Word2Vec on training nodes and build GGNN input')
    graphs.add_argument('--work-dir', type=Path, required=True)
    graphs.add_argument('--parsed-dir', type=Path)
    graphs.add_argument('--output-dir', type=Path, required=True)
    graphs.add_argument('--wv-epochs', type=int, default=10)
    graphs.add_argument('--seed', type=int, default=1000)
    graphs.set_defaults(run=build_graphs)
    split = commands.add_parser('split', help='Split graph JSON or create_ggnn_data shards')
    split.add_argument('--inputs', type=Path, nargs='+', required=True)
    split.add_argument('--output-dir', type=Path, required=True)
    split.add_argument('--graph-kind', choices=['full_graph', 'cgraph', 'dgraph', 'cdgraph'], default='full_graph')
    split.add_argument('--seed', type=int, default=1000)
    split.set_defaults(run=split_graphs)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
