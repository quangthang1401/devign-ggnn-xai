from dataclasses import dataclass
import gzip
from pathlib import Path
from typing import List

import numpy as np
import torch
import ijson


PARTS = ('train', 'valid', 'test')


class AdjacencyList:
    """Represent a single edge type in a batched graph."""

    def __init__(self, node_num: int, adj_list: List, device: torch.device):
        self.node_num = node_num
        self.data = torch.as_tensor(adj_list, dtype=torch.long, device=device).reshape(-1, 2)
        self.edge_num = len(self.data)

    @property
    def device(self):
        return self.data.device

    def __getitem__(self, item):
        return self.data[item]


class GGNNEntry:
    """One function graph using the format produced by create_ggnn_data.py."""

    def __init__(self, row, hdim, num_edge_types):
        self.features = torch.tensor(row['node_features'], dtype=torch.float32)
        self.label = row['targets'][0][0]
        if self.label not in (0, 1):
            raise ValueError('GGNN targets must be binary')
        if (self.features.ndim != 2 or self.features.shape[0] == 0
                or self.features.shape[1] != hdim or not torch.isfinite(self.features).all()):
            raise ValueError(f'Expected nonempty, finite node features of width {hdim}')
        self.edges = [[] for _ in range(num_edge_types)]
        for source, edge_type, target in row['graph']:
            if not all(isinstance(value, int) for value in (source, edge_type, target)):
                raise ValueError('Graph edges must contain integer indices')
            if not (0 <= source < len(self.features) and 0 <= target < len(self.features)):
                raise ValueError('Edge endpoint outside graph')
            if not 1 <= edge_type <= num_edge_types:
                raise ValueError(f'Edge type must be in 1..{num_edge_types}')
            self.edges[edge_type - 1].append((source, target))
        self.metadata = {key: row[key] for key in ('id', 'file_name', 'file_path', 'project', 'commit_id') if key in row}


@dataclass
class GGNNBatch:
    features: torch.Tensor
    adjacency_lists: List[AdjacencyList]
    graph_indices: torch.Tensor
    targets: torch.Tensor
    entries: List[GGNNEntry]


class GGNNDataset:
    def __init__(self, batch_size, hdim, num_edge_types=12):
        if min(batch_size, hdim, num_edge_types) <= 0:
            raise ValueError('Batch size, feature width and edge type count must be positive')
        self.batch_size = batch_size
        self.hdim = hdim
        self.num_edge_types = num_edge_types
        self.entries = {part: [] for part in PARTS}

    def add_data_entry(self, row, part='train'):
        self.entries[part].append(GGNNEntry(row, self.hdim, self.num_edge_types))

    @classmethod
    def from_directory(cls, input_dir, batch_size, num_edge_types=12):
        dataset = None
        for part in PARTS:
            path = Path(input_dir) / f'{part}_GGNNinput.json'
            if path.is_file():
                stream = path.open('rb')
            else:
                path = path.with_suffix('.json.gz')
                stream = gzip.open(path, 'rb')
            with stream as fp:
                for index, row in enumerate(ijson.items(fp, 'item', use_float=True)):
                    try:
                        if dataset is None:
                            dataset = cls(batch_size, len(row['node_features'][0]), num_edge_types)
                        dataset.add_data_entry(row, part)
                    except (ValueError, KeyError, TypeError, IndexError) as exc:
                        raise ValueError(f'{path}, entry {index}: {exc}') from exc
            if dataset is None or not dataset.entries[part]:
                raise ValueError(f'Empty {part} data in {path}')
        return dataset

    def iter_batches(self, part, device, shuffle=False):
        entries = self.entries[part]
        indices = np.arange(len(entries))
        if shuffle:
            np.random.shuffle(indices)
        for start in range(0, len(indices), self.batch_size):
            selected = [entries[index] for index in indices[start:start + self.batch_size]]
            yield self.prepare_data(selected, device)

    def prepare_data(self, entries, device):
        offsets = [[] for _ in range(self.num_edge_types)]
        graph_indices = []
        node_count = 0
        for graph_index, entry in enumerate(entries):
            graph_indices.extend([graph_index] * len(entry.features))
            for edge_type, edges in enumerate(entry.edges):
                offsets[edge_type].extend((source + node_count, target + node_count)
                                          for source, target in edges)
            node_count += len(entry.features)
        return GGNNBatch(
            features=torch.cat([entry.features for entry in entries]).to(device),
            adjacency_lists=[AdjacencyList(node_count, edges, device) for edges in offsets],
            graph_indices=torch.tensor(graph_indices, dtype=torch.long, device=device),
            targets=torch.tensor([entry.label for entry in entries], dtype=torch.float32, device=device),
            entries=entries,
        )
