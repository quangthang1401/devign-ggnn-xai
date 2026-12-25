# Devign GGNN baseline for XAI

This package contains the first successful Devign GGNN training snapshot and its original epoch-11 checkpoint. The GGNN uses 169 input features per node, 12 directed relation types, six propagation steps, 200 hidden dimensions, sum pooling and a binary linear head. The two included test graphs are enough for CPU inference and node attribution.

## Run on CPU

Use Python 3.11 or 3.12 in a clean virtual environment. Run commands from this directory. On Windows activate the environment with `.venv\Scripts\Activate.ps1`. On Linux use `source .venv/bin/activate`.

```sh
python -m venv .venv
# Activate the environment before installing dependencies.
python -m pip install -r requirements.txt
python -m unittest -v test_baseline
python explain.py --index 0 --output explanation.json
python explain.py --index 1 --output explanation-1.json
```

The two graphs correspond to test indices 0 and 3. Their logits are approximately -1.202589 and -0.557155, respectively. Both are classified as 0 at logit threshold 0. The second graph is a false negative. The test verifies that changing the target leaves inference unchanged.

## XAI interface

Use `load_model`, `read_graph` and `make_batch` from `explain.py`. The forward pass returns a logit per graph and its pooled embedding. The input batch exposes `features` of shape [nodes, 169], `adjacency_lists` in relation ID order, and `graph_indices`. Each edge in the input JSON is [source, relation, destination]. Node IDs start at 0 and relations start at 1. See [edge types](artifacts/edge_types.json).

The example computes Integrated Gradients of the class-1 logit with zero node features as baseline and fixed edges. It sums signed feature contributions per node. Positive values increase the logit relative to the baseline. Check the reported completeness error and increase `--steps` if needed. Scores describe this model's decision. They do not establish which lines contain a bug. The first 69 coordinates encode node types and the remaining 100 come from Word2Vec.

For the included examples, `node_metadata[i]` is aligned to `node_scores[i]` and gives the Joern type and original location when available. Some graph nodes have no source location. The original test archive contains graph features and edges only, with metadata about the function. To recover node locations, reparse the source with the same Joern and confirm node features and typed edges before using the mapping. Never assume a node index is a source line number.

## More inputs and original graph generation

Download the optional archive from **Releases ? v1.0.0 ? devign-ggnn-xai-assets.zip** using a GitHub account with read access, or use the copy provided with the standalone ZIP. Save it in the root of the checkout. Run the following command to verify SHA-256 and unpack the archive. To use a different download folder, pass the path to the ZIP as an argument.

```sh
python install_assets.py
```

The companion archive `devign-ggnn-xai-assets.zip` unpacks into `assets/` under this directory. It contains all 2,216 original test graphs, the three original Word2Vec files, two reference C functions, and the legacy Joern parser jars. For the full test file, use e.g. `python explain.py --graphs assets/graphs/test_GGNNinput.json.gz --index 3 --output explanation-full.json`. Reading a high index streams through earlier graphs.

To process C functions, install Java 8, install the extra dependencies and use the bundled legacy Joern runtime or a compatible build from [the upstream source](https://github.com/VulDetProject/ReVeal/tree/ca31b783384b4cdb09b69950e48f79fa0748ef1d/code-slicer/joern). The following example expects a new work directory. For a new function, put its C file into `work/sample/raw_code/` before parsing. The label is only metadata for inference.

```sh
python -m pip install -r requirements-pipeline.txt
python -m data_processing.prepare_ggnn parse --work-dir work/sample --joern assets/code-slicer/joern
python prepare_xai.py --parsed work/sample/parsed/example.c --word2vec assets/graphs/word2vec.model --label 0 --output work/example.json
python explain.py --graphs work/example.json --output explanation-custom.json
```

The assets include the two original input files under `assets/examples/raw_code/`. Copy them into the new raw_code folder and use the corresponding file name in place of `example.c`. The label can be read from the final suffix `_0.c` or `_1.c`. Keep the three Word2Vec files together. Use only trusted model files when loading Gensim. Features from a freshly trained Word2Vec may have a different coordinate system, even at the same width.

## Repeat preprocessing and training

Use the pinned CodeXGLUE Devign dataset in [the source manifest](reveal-source-manifest.json). Check the downloaded function.json against its recorded SHA-256 before processing. The large graph preparation and training stages are intended for a Kaggle runtime with enough RAM and disk space. Set `JAVA_TOOL_OPTIONS=-Xmx4g -Xss8m` for Joern. The parser writes to a new `parsed` directory. The original run used GPU cuda:0. Use `--device cpu` for a small smoke test.

```sh
python -m data_processing.prepare_ggnn export --dataset function.json --work-dir work/devign --conflicting-labels drop --seed 1000
python -m data_processing.prepare_ggnn parse --work-dir work/devign --joern assets/code-slicer/joern
python -m data_processing.prepare_ggnn graphs --work-dir work/devign --output-dir work/graphs --wv-epochs 10 --seed 1000
python -m Vuld_SySe.graph_network.train_ggnn --input-dir work/graphs --output-dir runs/ggnn --epochs 100 --batch-size 32 --seed 1000 --device cuda:0
python explain.py --graphs work/graphs/test_GGNNinput.json --checkpoint runs/ggnn/ggnn.pt --index 0
```

If using the original prepared splits directly, put train, valid and test `*_GGNNinput.json.gz` files together under `work/graphs/` and start at the training command. These are available to collaborators with access to the [private preprocessing output](https://www.kaggle.com/code/quangthangmzl/reveal-devign-preprocess/output). The packaged checkpoint and examples work offline after dependency installation. Rerunning preprocessing and training can change floating-point values or the selected epoch.

## Provenance and checks

The six preprocessing, data loader, network and training modules are copied from the source archives embedded in the original Kaggle preprocessing and training scripts. Node attribution and CSV-to-node alignment are separate helpers. The supplied GGNN used 17,671 training, 2,179 validation and 2,216 test graphs. See [training metrics](artifacts/metrics.json) and [preprocessing counts](artifacts/preprocessing_summary.json). Test F1 was 60.0569%, accuracy 55.6408% and BCE loss 0.812986. The checkpoint was selected by validation F1 with loss as tie-breaker. The quick examples are for verifying the pipeline, not estimating performance.

The original ReVeal code is under [its MIT license](LICENSE). Devign, the legacy Joern distribution and its dependencies retain their upstream terms.

The companion assets archive has SHA-256 `a378eb1aa3ec235a8db78445815bde3bf5c88f57aa0f0bba57b1c5554c3c6300`. The offline examples were checked against the original saved test embeddings. Re-parsing both inputs reproduced the original node features and multiset of typed edges. A separate 70-function CPU smoke run verified export, Joern, Word2Vec, graph creation, one training epoch, checkpoint reload and attribution. The shipped weights are from the original full run.
