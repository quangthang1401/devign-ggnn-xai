"""Convert one parsed Joern function with the original Word2Vec into a GGNN graph."""

import argparse
import csv
import json
from pathlib import Path

from gensim.models import Word2Vec

from data_processing.create_ggnn_data import edgeType_full, inputGeneration


def convert(directory, model, label):
    nodes, edges = directory / 'nodes.csv', directory / 'edges.csv'
    graph = inputGeneration(nodes, edges, label, model, edgeType_full)
    if graph is None:
        raise ValueError('Function is outside the baseline graph eligibility rules')
    with nodes.open(encoding='utf-8', newline='') as fp:
        table = {node['key']: node for node in csv.DictReader(fp, delimiter='\t') if node['type'] != 'File'}
    used = set()
    with edges.open(encoding='utf-8', newline='') as fp:
        for edge in csv.DictReader(fp, delimiter='\t'):
            if edge['type'] in edgeType_full and edge['start'] in table and edge['end'] in table:
                used.update((edge['start'], edge['end']))
    # The original converter numbers incident nodes in nodes.csv order.
    graph['node_metadata'] = [{'type': node['type'], 'location': node['location']}
                              for key, node in table.items() if key in used]
    if len(graph['node_metadata']) != len(graph['node_features']):
        raise ValueError('Node mapping is inconsistent')
    graph['file_name'] = directory.name
    return graph


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parsed', type=Path, required=True)
    parser.add_argument('--word2vec', type=Path, required=True)
    parser.add_argument('--label', type=int, choices=[0, 1], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    row = convert(args.parsed, Word2Vec.load(str(args.word2vec)), args.label)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps([row], allow_nan=False), encoding='utf-8')
