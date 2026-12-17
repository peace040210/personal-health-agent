# 栖步本地知识库的公开检索评测

评测问题是「输入原始问题后，相关文档能否排进前三？」本实验调用 [KnowledgeBase.search](../../health_agent/knowledge.py) 和 [LocalReranker](../../health_agent/reranker.py)，不用用户记录、在线取证或大语言模型。原有的 [中文合成回归](../../health_agent/rag_eval.py) 另测指标路由、引用和无证据时的响应。本页只衡量文档检索，不能直接推算回答正确率、引文正确率或线上效果。

## 数据和实验设计

- 中文使用 [MTEB MedicalRetrieval](https://huggingface.co/datasets/mteb/MedicalRetrieval/tree/bc05e883de33f26fb745fe57092796ceb65a48bb) 的完整 dev 分区。1,000 个问题，100,999 篇文本，每题只有一个标注正例。按文档 ID 的 SHA-256 排序后导入，避免文档 ID 与题号的相关性影响同分排序。占位标题只用标点，URL 不参与检索。用 SQLite FTS5 的中文二元组做 BM25，取前 12 篇分别比较原排序和交叉编码器重排。未在这一大库上运行向量召回。
- 英文使用 [BEIR NFCorpus](https://github.com/beir-cellar/beir#available-datasets) 的完整 test 分区。323 个问题，3,633 篇文档，11,654 个片段，12,334 条相关性标注。保留原始文档 ID，包括同文不同 ID 的情况。按项目默认规则切分正文，标题参与检索。比较 BM25、BM25 加 BGE-M3 向量召回、融合后加 BGE-reranker-v2-m3。两路各取前 20 个片段，按 RRF 融合，每路贡献为 1/(60 + 排名)，只对融合结果的前 12 个片段重排。每个来源 URL 最多保留两个片段。
- 两个分区使用各自原文题目和官方标注。题目不翻译、引用不扩写，不把标注文档补进候选。保留空结果。检查每个题号恰好出现一次、文档存在、候选一致，拒绝把模型失败后的回退计入重排成绩。两个语料的标注密度、语言、检索配置不同，应分开解读。

## 中文检索结果

| 排序方法 | 前三命中题数 | Hit@3 | MRR@3 | Recall@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 321/1,000 | 32.10% | 0.2918 | 37.80% | 0.3201 |
| BM25 → BGE 重排 | 380/1,000 | 38.00% | 0.3675 | 38.50% | 0.3727 |

同一批问题中，重排让 60 道题的标注文档进入前三，另有 1 道从第 2 名降到第 5 名。Hit@3 净增 5.90 个百分点，配对重采样 95% 区间为 +4.40 至 +7.40 个百分点。999 道题调用了重排，1 道没有候选，按未命中计。

**限制来自候选召回。** 只有 385 道题的标注文档进入了初排前 12 篇，换用任何只调整这批候选顺序的模型，最多再命中 5 题。在漏掉的 615 道题中，137 道的查询词元与标注文档没有交集，478 道有交集但没有排进前 12。前者可以单独验证语义召回，后者可以对照扩大检索范围的收益与重排开销。

## 英文检索结果

| 排序方法 | 前三命中题数 | Hit@3 | MRR@3 | Recall@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 175/323 | 54.18% | 0.4732 | 14.18% | 0.2856 |
| BM25 + BGE-M3，RRF 融合 | 201/323 | 62.23% | 0.5439 | 15.56% | 0.3265 |
| 融合 → BGE 重排 | 206/323 | 63.78% | 0.5511 | 15.58% | 0.3297 |

从 BM25 到融合加重排，前 3 篇新增命中 38 题、退步 7 题，净增 31 题。Hit@3 增加 9.60 个百分点，配对重采样 95% 区间为 +5.88 至 +13.62 个百分点。

分步对照显示，融合召回贡献了主要增幅。融合比 BM25 多命中 26 题，净增 8.05 个百分点，95% 区间为 +4.95 至 +11.46。重排再改对 15 题、退步 10 题，净增 1.55 个百分点，95% 区间为 −1.24 至 +4.64。该区间包含零，仍需更多证据判断重排在这类英文问题上的收益。

共有 228 题的标注文档出现在融合前 12 个片段中。最终结果按文档去重后，BM25 平均返回 7.52 篇文档，两个融合配置均为 9.18 篇。该语料每题可能有多个相关文档，所以「找到至少一篇」和「覆盖所有相关文档的比例」差别很大。

## 评分方法

[评分脚本](report.py)取系统最终返回的至多 12 个片段，同一文档仅保留首次出现的位置，按去重后的文档顺序评分。标注等级大于零视为相关，未标注按零分处理。标注可能没有覆盖全部相关文档。

| 指标 | 计算方式 |
| --- | --- |
| Hit@3 | 前三篇中至少出现一篇标注相关文档的问题占比 |
| MRR@3 | 首篇相关文档在前三时取排名倒数，否则为零，再按题平均 |
| Recall@10 | 前十篇覆盖的标注相关文档占该题全部相关文档的比例，再按题平均 |
| nDCG@10 | 相关等级作为线性增益，按排名对数折损，用该题全部标注的理想前十排序归一化 |

相关文档少于十篇或结果不足十篇时按实有文档计算，未返回的位置没有增益。对相同问题做配对自助重采样 2,000 次，随机种子 20261217，报告差值分布的第 2.5 和 97.5 百分位数。区间只反映这组题目的抽样波动。

## 复现

从仓库根目录运行。每种数据和模型版本使用单独的空目录。下载材料和本机索引都保存在仓库外。数据下载后按 [中文文件](medical.py) 与 [英文压缩包](dataset.py) 中固定的 SHA-256 校验。请按上游数据与模型各自的使用条件获取文件。

准备 Python 3.11 以上、SQLite FTS5 以及 [BGE-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) 的本地模型目录。只跑中文 BM25 时只需额外安装 DuckDB。完整复现需要 NumPy、PyTorch、Transformers 和本地 Ollama 服务。

```sh
python -m pip install ".[rag]" duckdb numpy
export RERANKER_DIR=/path/to/bge-reranker-v2-m3
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -m unittest discover -s tests -p test_public_retrieval.py

zh=../public-retrieval/medical
mkdir -p "$zh"
revision=bc05e883de33f26fb745fe57092796ceb65a48bb
for src in data corpus queries
do
    curl --fail --location "https://huggingface.co/datasets/mteb/MedicalRetrieval/resolve/$revision/$src/dev-00000-of-00001.parquet" -o "$zh/$src.parquet"
done
python -m experiments.retrieval_benchmark.medical "$zh"
python -m experiments.retrieval_benchmark.report medical "$zh" --baseline
python -m experiments.retrieval_benchmark.rank medical "$zh" "$RERANKER_DIR"
python -m experiments.retrieval_benchmark.report medical "$zh"
```

英文实验需要 [BGE-M3](https://ollama.com/library/bge-m3)。本次使用本地 Ollama，服务端上下文长度 1,024，单路并行。确认模型版本后建立索引。已完成批次的 1,024 维向量缓存在本地，按模型名和原始文本索引。如果模型权重变更，请换用新目录。

```sh
en=../public-retrieval/nfcorpus
mkdir -p "$en"
curl --fail --location https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip -o "$en/nfcorpus.zip"
ollama pull bge-m3
ollama list
python -m experiments.retrieval_benchmark.dataset "$en"
python -m experiments.retrieval_benchmark.rank nfcorpus "$en" "$RERANKER_DIR"
python -m experiments.retrieval_benchmark.report nfcorpus "$en"
```

[排序脚本](rank.py)用 NumPy 批量计算英文查询的向量内积，保留原实现同分时按内部行号降序的规则。每隔 40 题与原始逐行计算核对一次前 20 名，遇到差异立即停止。中文重排若中断，可在数据和模型都未改变时追加 `--resume`，脚本会检查已保存的题号与候选集。完整运行生成逐题排名 `ranks.jsonl`、指标明细 `report.csv` 和含配对差值的汇总 `report.json`。

本次在 Apple Silicon 上运行，使用 Ollama 0.40.14、PyTorch 2.14.0.dev20260614、Transformers 4.57.6 和 NumPy 2.5.5。交叉编码器在 MPS 上以 FP16 运行，最大序列长度 512。硬件或库版本变化可能影响分数接近的排序。

| 本地文件 | SHA-256 或模型摘要 |
| --- | --- |
| Ollama bge-m3:latest | `7907646426070047a77226ac3e684fbbe8410524f7b4a74d02837e43f2146bab` |
| 重排 model.safetensors | `d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286` |
| 重排 tokenizer.json | `69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15` |
