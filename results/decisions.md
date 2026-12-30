# ModelPort retrieval decisions

**Development pilot · 30 questions · 8 families · top 5 passages**

Start the prototype with BM25 and BGE, reciprocal rank fusion, no framework filter and a configurable reranking depth of 10. This recovered all labeled evidence for **22 of 30 questions (73.33%)** on the expanded collection. The proposed 85% release target requires at least 26 of 30 on a sample this size. Evaluate on independent families before making a release claim.

## What the numbers mean

Notebook 02 defines 30 synthetic questions with evidence, including 10 that require multiple facts. The separate clarification has no evidence groups and is excluded. A hit means at least one required group appears in the top five. Complete coverage requires every group. An equivalent passage outside the labeled spans can still score as a miss.

| Configuration | Corpus | Complete | p95 (ms) | Timed operation |
|---|---|---:|---:|---|
| Terms | ONNX | 16/30 | 1.11 | Query and ranking |
| BM25 | ONNX | 20/30 | 0.24 | Query and ranking |
| BGE | ONNX | 19/30 | 21.65 | Query encoding and ranking |
| E5 | ONNX | 17/30 | 21.27 | Query encoding and ranking |
| Fusion only | Expanded | 21/30 | 0.003 | List copy, no reranker |
| Fusion + top 10 | Expanded | 22/30 | 222.97 | Reranking only |
| Fusion + top 30 | Expanded | 20/30 | 636.15 | Reranking only |

The hybrid rows use filter mode `none`. Notebook 06 starts timing after retrieval and fusion. End-to-end latency and cost remain unmeasured. Each p95 uses 30 observations, so repeat the timings on the serving host.

## Decisions and trade-offs

1. **Chunk by section at 256 tokens.** Notebook 03 kept table rows separate and used about 10% overlap. This preserved all 30 questions’ evidence in 1,448 ONNX chunks. Fixed 256-token windows lost evidence for questions 3, 4, 14 and 17. Both 512-token runs preserved the evidence too. The shorter setting leaves more room for multiple passages and model prefixes. The expanded collection has 1,546 chunks.
2. **Pair BM25 with BGE.** BM25 led the initial run. BGE beat E5 by two complete questions. Notebook 06 combines their top 30 lists using reciprocal rank fusion with constant 60. On the expanded corpus, fusion covered 21 questions versus 19 for either component alone.
3. **Keep the filter off by default.** A 10% ONNX preference and a strict ONNX filter gave the same aggregate coverage as no filter at each tested depth. Only apply strict filtering when scope is known.
4. **Keep depth 10 provisional.** It gained four complete questions and lost three versus fusion alone, a net gain of 3.33 percentage points. Its 223 ms reranking p95 meets the pilot budget of 250 ms. Depth 30 lost coverage and took longer. Keep depth zero available for comparison. The context cap is 1,500 tokens.
5. **Review the remaining failures.** At depth 10, questions 3, 4, 10, 11, 19, 20, 25 and 26 missed labeled evidence. Inspect operator revisions and alternative supporting passages before changing the labels or tuning retrieval.

## Expansion and interference

Notebook 05 adds TensorFlow, LiteRT, Raspberry Pi and Micro documentation cumulatively to ONNX. Across 480 paired comparisons, 18 top-five lists changed, one lost complete coverage and none gained it. Each stage adds one source, so this is a small test of interference.

At the Micro stage BM25 dropped from 20/30 to 19/30. Question 12 needs chunks 62 and 63 for the zero-padding explanation. Chunk 91 displaced 63 at rank five. All five results were still ONNX passages. A change in BM25 corpus statistics is a possible explanation. The rankings alone cannot establish the cause.

## Answers and CPU measurements

- **07–08.** The depth-10 review covers 180 rows. Extractive action accuracy was 18/30 with gold evidence, 19/30 with retrieved evidence and 20/30 with incomplete evidence. The family-weighted change from gold to retrieved was +4.38 percentage points (bootstrap interval −15 to +25). The AI reviewer also wrote the generated responses and marked all 90 actions correct. All counted claims were marked supported. These self-scores need independent review before judging a deployed generator.
- **01 and 09.** For the tiny resize fixture, each model had 50 warm-ups and 200 measured single-thread CPU calls. Median/p95 latency was 0.0122/0.01573 ms with align_corners disabled and 0.0118/0.01342 ms enabled. Maximum errors against the corresponding PyTorch outputs were 9.54e-7 and 1.91e-6. Both passed the notebook tolerance. Pi and ESP32 performance remain unmeasured.

## Reading the CSVs

- [baseline.csv](baseline.csv) summarizes the initial ONNX-only run from `work/onnx_initial.csv`, matching notebook 04’s saved output. All 720 ranking records across six cutoffs matched the ONNX subset of the later run apart from timing.
- [comparison.csv](comparison.csv) summarizes `work/rankings.csv` and `work/hybrid.csv` at k=5. The first 20 rows compare each method with its ONNX results within the expanded run. The last nine compare each hybrid configuration with depth zero under the same filter. Stage `micro` includes all five source categories.
- Rates are fractions from 0 to 1. `change_pp` is the difference in percentage points. Lost, gained and changed rankings count paired questions. A change in order alone counts as a changed ranking. Blank filter and depth values apply to individual methods. Latency excludes downloads, indexing and passage embedding.

## Reproduction record

The device manifest identifies an Intel Core i7-14650HX on Windows 11 build 26300. Notebook metadata records Python 3.14.5. Notebook 01 records PyTorch 2.13.0+cu130, ONNX 1.23.2 and ONNX Runtime 1.32.0. Retrieval ran on CPU. A separate retrieval host manifest was not recorded.

Current local package versions (historical retrieval versions were not separately pinned): numpy 2.4.6, pandas 3.0.3, bm25s 0.3.18, transformers 5.24.1, sentence-transformers 6.3.0, beautifulsoup4 4.15.0.

### Model revisions

- BAAI/bge-small-en-v1.5 `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- intfloat/e5-small-v2 `ffb93f3bd4047442299a41ebb6fa998a38507c52`
- cross-encoder/ms-marco-MiniLM-L-6-v2 `233902d25c440f23af6f7d6e94d2946bac0bee0a`

### Snapshot fingerprints

SHA-256 of local experiment inputs. The inventory includes the source URLs.

- `source_inventory.csv` · `375b86e58c0871322d12b5f0532022bdb7424ffd328671fd2431736d0b668011`
- `gold_v1.jsonl` · `8ce2d01e02a5f29fa34fb48038dc46036b18a6f25e541a4835d4fd4931cc7c90`
- `chunks.jsonl` · `fcbca3146604b6eafd52d5eca1e7003542764269594815ccb420b96074bafefb`
- `labels.json` · `f19e5062cce53f08ad11248472d0ea27d8a7cd3d0ac27a3f3a7c4a7d685e02a7`
- `onnx_initial.csv` · `0c07959484b07e2b0259b8ee0f3652adbab6d8577d956b8b44cba13e5371e868`
- `rankings.csv` · `2db5d87b89240a34d06667089b6e6850b0dcfd88e659acce0469c1c3c6961ccc`
- `hybrid.csv` · `db3f95c26c6f27ce67263bdb1f61575978b8678986b2cc633692064a870fab09`

### Source page hashes

| Stage | Page | SHA-256 of downloaded bytes |
|---|---|---|
| onnx | matrix | `f51ef3def402ee64ed398c4243999e134c03e95975d5067c170d1610d0f90b8a` |
| onnx | export | `2474e77a41de40eb57202cccfa5bceb7c43cdfc81c1cd9b33ad8572436d81335` |
| onnx | quantization | `104a6b995ac0a5c33ef399adb79294e8c123ca0099e0be43909a3339ff3ae206` |
| onnx | IR | `dc310507fe1e7745cfa01cb81910168680b946fccac47b4bd92d9e3deb083448` |
| onnx | Resize | `05f57b3ac5358560654e2e6d3b0cd6f8679dad15f19a13875828cb91350eb25e` |
| onnx | Conv | `8209124de59d33579516b8f715d215aa930d27ffa98980363358e79dd51617d8` |
| onnx | Add | `288c28d89d83d6f8904c822b1f7f9ea5118c0a39cd850e2207491fcf3d250c07` |
| onnx | Relu | `f89c0b9c3873977309b3a32c3223cbc9e631decd7b26ce62e623c87445987578` |
| onnx | Softmax | `50dc15a92290a366007a54ea0f531db059c2a5a5fb04a468466212759f33e359` |
| onnx | MaxPool | `5061ce96b1e8ba224dbaad83318e65a6540805db96fb26435648a2841e49a52d` |
| onnx | AveragePool | `73a4fc0e6f41330c38641f7ec25ee5f36b47e768d2fd8900a2b6ef15077db804` |
| onnx | Flatten | `1a5ec9e579aa416e601efdd13e3ced80173a0bebf54cb8e226f5973774fb33a9` |
| onnx | Reshape | `db80a7331a70a008276e6dcba06e778469bd2c1852d3ffb3fea30cdab8accb0b` |
| onnx | Transpose | `0cb02e9371a590f3a27a89a581d6480e32ec340d51e75f5530fb825617a25324` |
| onnx | MatMul | `d08782d928f2fae916d41008dec79cd3c342a2f6f058027bd5208f3509f553e4` |
| onnx | Gather | `97d6e8ccf226577f243ed424054831ae7f877bec65a034410a5ed74a78ef6948` |
| onnx | Pad | `7d25d7705cb5411e88a51dd10ff633dc7adbba0e7887fb95f73b7863dc73e5ee` |
| onnx | Slice | `4f5911e01302f65b01870ce72ebe4e60f9908d34ba81dc42ed7f65bebf02b264` |
| onnx | Concat | `85d394d67e3f6212e42ef03fc209752f024eef3564197f76a8d942680f1ed018` |
| onnx | Cast | `fbb26c22059a4ba7ab57a9c04044950435d5bdc02d3ab72aa9d5ac576644200e` |
| tensorflow | SavedModel | `6228e1c6af4191eae49c3ff27a3ffb694c02e9a13876f6b845acc90720b8c2d0` |
| litert | LiteRT | `c395156aaf07c83dac32b66895741f6636bf9b8d57fa4276e7b562c1e3779ea3` |
| pi | PiProcessors | `20ca7f0a78ed9ae12a8684bd088c3550f1290692f3e9ae7b1d4b6eaaab40109e` |
| micro | S3Memory | `46181579bde045ad94ad4f58f6b86b639462cd47167093e066dea5e54e4c24bf` |
