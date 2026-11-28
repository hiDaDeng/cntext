# cntext：面向计算社会科学的文本分析工具库

English version: [README.md](README.md)

`cntext` 是一个面向计算社会科学、管理学、心理学、传播学和数字行为研究的 Python 文本分析工具库。它支持文件读取、内置词典、词频统计、可读性、情感分析、文本相似度、词向量训练、语义投影、WEPA 构念测量、绘图和大模型辅助结构化分析。

本版本重点支持 **Word Embedding Projection Approach, WEPA**：通过理论驱动的正负锚词构造语义概念轴，再将文本投影到该轴上，得到构念相关语言显著性指标。

cntext 能帮助研究者完成：

1. 从非结构化文件构建结构化研究数据
   - 用 `ct.read_files()` 将多个 `txt`、`pdf`、`docx`、`csv`、`xlsx` 或 `xls` 文件汇总为可分析表格。
   - 用 `ct.extract_mda()` 从中文上市公司年报中提取管理层讨论与分析（MD&A）。
   - 在词典分析、词向量训练或 LLM 辅助编码前，用 `ct.clean_text()` 清洗中文或英文文本。
2. 进行透明、可复核的传统文本分析
   - 用 `ct.word_count()` 和 `ct.word_hhi()` 计算词频与词汇集中度。
   - 使用内置或自定义词典进行情感分析、语义类别计数或带权重打分。
   - 用 `ct.word_in_context()` 查看关键词上下文，辅助词典验证。
3. 训练和使用领域词向量
   - 基于本地语料训练 `Word2Vec`、`GloVe` 或 `FastText`。
   - 使用词语相似度和类比任务评估模型。
   - 用词向量近邻或共现方法扩展种子词典。
4. 用理论驱动的语义投影测量构念
   - 构造“承诺 vs 回避”“创新 vs 保守”等语义概念轴。
   - 将词语或文本投影到语义轴上。
   - 使用 `anchor_pole_diagnostics()` 和 `semantic_axis_stability()` 诊断锚词分离度和概念轴稳定性。
5. 将规则式流程与大模型结构化分析结合
   - 定义任务提示词与输出结构。
   - 使用 LLM 做分类、抽取、摘要和理论指导的文本标注。

## 目录

- [安装](#安装)
- [快速开始](#快速开始)
- [WEPA：词嵌入投影法](#wepa词嵌入投影法)
- [模块总览](#模块总览)
- [1. IO 模块](#1-io-模块)
- [2. Stats 模块](#2-stats-模块)
- [3. Plot 模块](#3-plot-模块)
- [4. Model 模块](#4-model-模块)
- [5. Mind 模块](#5-mind-模块)
- [6. LLM 模块](#6-llm-模块)
- [WEPA 锚词词典格式](#wepa-锚词词典格式)
- [负责任使用](#负责任使用)
- [文档](#文档)
- [引用](#引用)
- [许可证](#许可证)

## 安装

安装最新版：

```bash
pip install cntext --upgrade
```

推荐 Python 版本：`3.9` 到 `3.12`。

从本地仓库开发安装：

```bash
pip install -e .
```

## 快速开始

```python
import cntext as ct

print(ct.__version__)
ct.hello()
```

读取内置词典并进行情感分析：

```python
import cntext as ct

text = "The product is useful, reliable, and easy to use."
dict_data = ct.read_yaml_dict("en_common_NRC.yaml")

result = ct.sentiment(
    text=text,
    diction=dict_data["Dictionary"],
    lang="english",
)
print(result)
```

## WEPA：词嵌入投影法

WEPA 是一种理论驱动的语义投影流程，用于从用户生成文本中测量构念相关语言显著性。它把心理、行为或社会科学构念表示为词向量空间中的一条双极语义轴。语义轴由理论定义的正向锚词和负向锚词构造，然后文本被投影到该轴上。

最短用法：

```python
import cntext as ct

wv = ct.load_w2v("/path/Embeddings.bin")

score = ct.wepa(
    wv=wv,
    text="I will persist and focus on this goal",
    poswords=["commit", "persist", "focus"],
    negwords=["quit", "avoid", "delay"],
    lang="english",
)
```

展开流程：

```python
import cntext as ct

wv = ct.load_w2v("outputs/corpus-Word2Vec.200.15.bin")

axis = ct.generate_concept_axis(
    wv=wv,
    poswords=["commit", "persist", "focus"],
    negwords=["quit", "avoid", "delay"],
)

score = ct.project_text(
    wv=wv,
    text="I will persist and focus on this goal",
    axis=axis,
    lang="english",
)
```

WEPA 分数应被解释为文本中的构念相关语言显著性，而不是潜在心理状态的直接观测、临床诊断、因果效应或严格测量不变性的证明。锚词词典具有语境依赖性，迁移到新平台、新语言或新文化场景前，需要理论论证、专家审查和经验验证。

可运行的最小示例：

```bash
python3 examples/wepa_minimal_example.py
```

运行 WEPA 测试：

```bash
python3 -m pytest tests/test_wepa.py
```

## 模块总览

| 模块 | 主要功能 | 典型函数 |
| --- | --- | --- |
| `io` | 文件读取、词典读取、文本清洗、语料准备 | `read_pdf`, `read_docx`, `read_file`, `read_files`, `read_yaml_dict`, `clean_text` |
| `stats` | 词频、可读性、情感分析、文本相似度、政策不确定性、品牌语义分数 | `word_count`, `readability`, `sentiment`, `epu`, `fepu`, `semantic_brand_score` |
| `plot` | 中文绘图设置、词汇离散图 | `matplotlib_chinese`, `lexical_dispersion_plot1`, `lexical_dispersion_plot2` |
| `model` | 词向量训练、模型读取、模型评估、词典扩展 | `Word2Vec`, `GloVe`, `FastText`, `load_w2v`, `expand_dictionary` |
| `mind` | 语义中心、概念轴、WEPA、语义投影、稳定性诊断、语义距离 | `generate_concept_axis`, `anchor_pole_diagnostics`, `semantic_axis_stability`, `wepa` |
| `llm` | 调用大模型做结构化文本分析 | `llm`, `analysis_by_llm`, `text_analysis_by_llm` |

典型研究工作流：

- **文档转数据工作流**：用 `get_files()` 定位文件，用 `read_files()` 构建 DataFrame，用 `clean_text()` 规范化文本，再用 `word_count()` 或 `sentiment()` 生成文档层变量。
- **年报文本工作流**：用 `read_pdf()` 提取报告文本，用 `extract_mda()` 抽取 MD&A，再用 `fepu()` 或自定义词典构造企业文本指标。
- **词典分析工作流**：用 `get_dict_list()` 查看内置词典，用 `read_yaml_dict()` 读取 YAML 词典，结合研究领域修改后，用 `sentiment()` 或 `sentiment_by_valence()` 计分。
- **词向量工作流**：准备领域语料，训练 `Word2Vec()` 或 `GloVe()`，评估模型质量，再使用 `expand_dictionary()`、`generate_concept_axis()`、`project_text()` 或 `wepa()`。
- **WEPA 测量工作流**：从理论定义构念两极，用 `anchor_pole_diagnostics()` 验证锚词，用 `generate_concept_axis()` 构造语义轴，用 `wepa()` 计算文本分数，并用 `semantic_axis_stability()` 检查纵向可比性。

## 1. IO 模块

IO 模块用于读取文件、读取内置词典、批量构建文本数据集和清洗文本。

| 函数 | 功能 | 主要参数 | 返回 |
| --- | --- | --- | --- |
| `get_cntext_path()` | 查看 cntext 安装路径 | 无 | 路径字符串 |
| `get_dict_list()` | 查看内置 YAML 词典列表 | 无 | 词典文件名列表 |
| `read_yaml_dict(yfile, is_builtin=True)` | 读取内置或自定义 YAML 词典 | `yfile`：词典名或路径；`is_builtin`：是否读取内置词典 | 包含元信息和 `Dictionary` 字段的字典 |
| `detect_encoding(file, num_lines=100)` | 检测文本文件编码 | `file`：文件路径；`num_lines`：读取行数 | 编码名称 |
| `get_files(fformat)` | 按路径模式查找文件 | `fformat`：如 `"data/*.txt"` | 文件路径列表 |
| `read_pdf(file)` | 读取 PDF 文本 | `file`：PDF 路径 | 文本字符串 |
| `read_docx(file)` | 读取 Word 文档文本 | `file`：docx 路径 | 文本字符串 |
| `read_file(file, encoding="utf-8")` | 读取单个文本文件 | `file`：路径；`encoding`：编码 | 文本字符串 |
| `read_files(fformat, encoding="utf-8")` | 批量读取文件并返回表格 | `fformat`：路径模式；`encoding`：编码 | pandas DataFrame |
| `extract_mda(text, kws_pattern="")` | 从年报文本中提取 MD&A | `text`：年报文本；`kws_pattern`：自定义标题规则 | MD&A 文本 |
| `traditional2simple(text, mode="t2s")` | 繁简转换 | `text`：文本；`mode`：转换模式 | 转换后的文本 |
| `fix_text(text)` | 修复乱码、全角半角等问题 | `text`：原始文本 | 修复后的文本 |
| `fix_contractions(text)` | 展开英文缩写 | `text`：英文文本 | 处理后的文本 |
| `clean_text(text, lang="chinese")` | 中英文文本清洗 | `text`：文本；`lang`：`"chinese"` 或 `"english"` | 清洗后的文本 |

示例：

```python
import cntext as ct

df = ct.read_files("data/*.txt", encoding="utf-8")
dict_data = ct.read_yaml_dict("zh_common_HowNet.yaml")
cleaned = ct.clean_text("政策不确定性增加，公司面临较大风险。", lang="chinese")
```

常见内置词典：

| 词典文件 | 语言 | 典型用途 |
| --- | --- | --- |
| `zh_common_HowNet.yaml` | 中文 | 知网风格的通用正负情感词。 |
| `zh_common_DUTIR.yaml` | 中文 | 大连理工情感本体，包含乐、怒、哀、惧、惊、好、恶等类别。 |
| `zh_common_NTUSD.yaml` | 中文 | 繁体中文情感词典。 |
| `zh_common_LoughranMcDonald.yaml` | 中文 | 金融领域正负情感词。 |
| `zh_common_EPU.yaml` | 中文 | 新闻文本经济政策不确定性词表。 |
| `zh_common_FEPU.yaml` | 中文 | 企业文本不确定性感知词表。 |
| `zh_valence_ChineseEmoBank.yaml` | 中文 | 中文词语效价与唤醒度资源。 |
| `zh_valence_SixSemanticDimensionDatabase.yaml` | 中文 | 六维语义资源：视觉、社会性、情绪、时间、空间、运动。 |
| `en_common_NRC.yaml` | 英文 | NRC 情绪与情感类别。 |
| `en_common_LoughranMcDonald.yaml` | 英文 | 金融文本情感词典，含负面、正面、不确定、诉讼、模态、约束等类别。 |
| `en_common_LSD2015.yaml` | 英文 | Lexicoder Sentiment Dictionary。 |
| `en_common_SentiWS.yaml` | 德文 | 德文正负情感词。 |
| `en_valence_Concreteness.yaml` | 英文 | 英文具体性评分。 |
| `enzh_common_StopWords.yaml` | 中英 | 中英文停用词。 |
| `enzh_common_AdvConj.yaml` | 中英 | 副词和连词，适合修辞或上下文分析。 |

YAML 词典通常包含以下字段：

- `Name`：词典名称。
- `Desc`：词典说明或概念定义。
- `Refer`：来源或参考文献。
- `Category`：词典类别。
- `Dictionary`：类别到词语列表或权重条目的映射。

自定义词典建议保持这一结构，便于检查、引用和复用。

文件匹配规则示例：

| 模式 | 含义 |
| --- | --- |
| `"*.txt"` | 当前目录下所有 txt 文件。 |
| `"data/*.txt"` | `data` 文件夹下所有 txt 文件。 |
| `"reports/*.pdf"` | `reports` 文件夹下所有 PDF 文件。 |
| `"data/**/*.txt"` | 嵌套文件夹中的 txt 文件，取决于底层 glob 行为是否支持递归。 |

`read_files()` 的典型输出字段：

- `file`：来源文件名或路径。
- `doc`：抽取出的文档文本。

`extract_mda()` 默认覆盖常见中文年报章节标题，例如：

```text
董事会报告|董事会报告与管理讨论|企业运营与管理评述|经营总结与分析|管理层评估与未来展望|董事局报告|管理层讨论与分析|经营情况讨论与分析|经营业绩分析|业务回顾与展望|公司经营分析|管理层评论与分析|执行摘要与业务回顾|业务运营分析
```

如果报告使用特殊章节标题，可以传入自定义 `kws_pattern`，并人工检查抽取结果。

## 2. Stats 模块

Stats 模块提供传统文本统计、词典打分、上下文检索、政策不确定性指标、语义品牌分数和文本相似度。

| 函数 | 功能 | 主要参数 | 返回 |
| --- | --- | --- | --- |
| `word_count(text, lang="chinese")` | 统计词频 | `text`：文本；`lang`：语言 | 词频结果 |
| `readability(text, lang="chinese", syllables=3)` | 计算可读性指标 | `text`：文本；`lang`：语言；`syllables`：音节阈值 | 可读性指标 |
| `sentiment(text, diction, lang)` | 无权重或等权重词典情感分析 | `text`：文本；`diction`：词典；`lang`：语言 | 各类别情感词频或分数 |
| `sentiment_by_valence(text, diction, lang)` | 带权重词典情感分析 | `text`：文本；`diction`：带权重词典；`lang`：语言 | 加权情感结果 |
| `word_in_context(text, keywords, window=3, lang="chinese")` | 提取关键词上下文 | `keywords`：目标词；`window`：窗口大小 | pandas DataFrame |
| `epu()` | 计算新闻经济政策不确定性 EPU | 通常使用内置规则 | pandas DataFrame |
| `fepu(text, ep_pattern="", u_pattern="")` | 计算企业不确定性感知 FEPU | `text`：年报或 MD&A 文本；可自定义规则 | FEPU 指标 |
| `semantic_brand_score(text, brands, lang="chinese", co_range=7, link_filter=2)` | 计算语义品牌分数 | `brands`：品牌或关键词；`co_range`：共现窗口；`link_filter`：过滤阈值 | pandas DataFrame |
| `cosine_sim(text1, text2, lang="chinese")` | 余弦相似度 | `text1`, `text2`：两个文本 | 相似度 |
| `jaccard_sim(text1, text2, lang="chinese")` | Jaccard 相似度 | `text1`, `text2` | 相似度 |
| `minedit_sim(text1, text2, lang="chinese")` | 最小编辑距离相似度 | `text1`, `text2` | 相似度 |
| `simple_sim(text1, text2, lang="chinese")` | 简单文本相似度 | `text1`, `text2` | 相似度 |
| `word_hhi(text)` | 计算词汇集中度 HHI | `text`：文本 | HHI 值 |

示例：

```python
import cntext as ct

text = "政策不确定性增加，公司面临较大风险。"

freq = ct.word_count(text, lang="chinese")
sent = ct.sentiment(
    text=text,
    diction=ct.read_yaml_dict("zh_common_HowNet.yaml")["Dictionary"],
    lang="chinese",
)
sim = ct.cosine_sim("企业创新能力提升", "公司研发能力增强", lang="chinese")
```

普通情感词典格式：

```python
dictionary = {
    "positive": ["good", "reliable", "useful"],
    "negative": ["bad", "risky", "weak"],
}
```

每个键会被视为一个类别，cntext 会统计分词后文本中各类别词出现的次数。该方法透明、可解释，但结果依赖词典覆盖率、分词质量和语料领域适配程度。

带权重词典格式：

```python
weighted_dictionary = {
    "word": ["good", "bad", "uncertain"],
    "valence": [1.0, -1.0, -0.3],
}
```

当希望根据匹配词数量归一化时，可使用均值型分数；当文档长度或表达强度本身具有研究含义时，可使用总量型加权分数。

`word_in_context()` 会返回关键词及其上下文窗口，适合在正式使用词典前检查词义是否符合预期。

`fepu()` 的常用参数：

- `text`：企业文本，通常是年报或 MD&A。
- `ep_pattern`：可选的经济政策词语规则。
- `u_pattern`：可选的不确定性词语规则。

`semantic_brand_score()` 通常包含以下指标：

- `prevalence`：品牌或目标词出现频率。
- `diversity`：与目标词相连的词语多样性。
- `connectivity`：目标词在共现网络中的连接中心性。
- `SBS`：综合语义品牌分数。

`word_hhi()` 的解释：

- HHI 越高，表示少数词更集中地支配文本。
- HHI 越低，表示词语使用更均匀。
- HHI 是描述性指标，应结合文本长度和预处理方式解释。

## 3. Plot 模块

Plot 模块用于绘制词汇离散图，并处理 Matplotlib 中文显示问题。

| 函数 | 功能 | 主要参数 | 返回 |
| --- | --- | --- | --- |
| `matplotlib_chinese()` | 设置 Matplotlib 中文字体 | 无 | Matplotlib 配置生效 |
| `lexical_dispersion_plot1(text, targets_dict, lang, title, figsize)` | 在单个文本中展示多类目标词出现位置 | `text`：文本；`targets_dict`：分类词典；`lang`：语言 | 图形对象 |
| `lexical_dispersion_plot2(texts_dict, targets, lang, title, figsize)` | 在多个文本中展示目标词相对位置 | `texts_dict`：多个文本；`targets`：目标词 | 图形对象 |

## 4. Model 模块

Model 模块用于训练、读取和评估词向量模型，也支持基于共现或词向量的词典扩展。

| 函数 | 功能 | 主要参数 | 返回 |
| --- | --- | --- | --- |
| `Word2Vec(corpus_file, encoding, lang="chinese", ...)` | 训练 Word2Vec 模型 | `corpus_file`：语料文件；`encoding`：编码；`lang`：语言；其他为训练参数 | 模型文件或模型对象 |
| `GloVe(corpus_file, encoding, lang="chinese", ...)` | 训练 GloVe 模型 | `corpus_file`：语料；`encoding`：编码；窗口、维度等参数 | 模型文件或模型对象 |
| `FastText(corpus_file, encoding, lang="chinese", ...)` | 训练 FastText 模型 | 语料、编码、语言和训练参数 | 模型文件或模型对象 |
| `SoPmi(corpus_file, seed_file, lang="chinese")` | 使用共现语义倾向扩展词典 | `corpus_file`：语料；`seed_file`：种子词 | 扩展结果 |
| `load_w2v(wv_path)` | 读取 cntext 训练或兼容格式的词向量 | `wv_path`：模型路径 | `KeyedVectors` |
| `glove2word2vec(glove_file, word2vec_file)` | 将 GloVe 文本格式转为 word2vec 文本格式 | 输入和输出路径 | 转换后的文件 |
| `evaluate_similarity(wv, file=None)` | 使用词语相似度任务评估模型 | `wv`：词向量；`file`：评估集 | 评估结果 |
| `evaluate_analogy(wv, file=None)` | 使用类比任务评估模型 | `wv`：词向量；`file`：评估集 | 评估结果 |
| `expand_dictionary(wv, seeddict, topn=100)` | 根据词向量近邻扩展词典 | `wv`：词向量；`seeddict`：种子词典；`topn`：候选数量 | 扩展词典 |

示例：

```python
import cntext as ct

wv = ct.Word2Vec(
    corpus_file="data/corpus.txt",
    encoding="utf-8",
    lang="chinese",
    vector_size=200,
    window=15,
)

loaded_wv = ct.load_w2v("outputs/corpus-Word2Vec.200.15.bin")
ct.evaluate_similarity(loaded_wv)
```

词典扩展只能生成候选词，正式研究中仍需要人工审查、理论筛选和经验验证。

`Word2Vec()` 关键参数：

- `corpus_file`：纯文本语料文件路径。
- `lang`：预处理语言，常用 `"chinese"` 或 `"english"`。
- `dict_file`：可选的中文分词用户词典。
- `stopwords_file`：可选停用词文件。
- `vector_size`：词向量维度。
- `window_size`：上下文窗口大小。
- `min_count`：进入词表的最低词频。
- `max_iter`：训练迭代次数。
- `only_binary`：是否只保存二进制模型文件。

词向量训练建议：

- 语料越大、语义区分越复杂，可以适当增加 `vector_size`。
- 若研究关注较宽泛的主题语境，可以适当增加 `window_size`。
- 噪声较多时可提高 `min_count`，但要检查锚词是否仍在词表中。
- 用于 WEPA 时，应报告语料来源、平台、时间范围、分词方式、维度、窗口、最低词频和迭代次数。

`GloVe()` 关键参数：

- `max_memory`：底层 GloVe 流程使用的内存上限。
- `x_max`：GloVe 权重截断参数。
- `max_iter`：训练迭代次数。
- `window_size`：共现窗口大小。

模型评估说明：

- `evaluate_similarity()` 用词语相似度任务检查模型。
- `evaluate_analogy()` 用类比任务检查模型。
- 通用评估集只能提供粗略参考；对于金融、运动、医疗、政策等专门语料，领域评估集往往更有意义。

读取模型后，建议检查任务词或锚词覆盖率：

```python
anchors = ["commit", "persist", "focus", "quit", "avoid", "delay"]
coverage = [word for word in anchors if word in loaded_wv]
print(coverage)
```

推荐词典扩展流程：

1. 从理论驱动的小规模种子词典出发。
2. 用 `expand_dictionary()` 在领域词向量中收集近邻候选词。
3. 删除歧义词、过度泛化词和不符合领域语境的词。
4. 用 `word_in_context()` 查看候选词上下文。
5. 记录纳入与排除标准。

## 5. Mind 模块

Mind 模块提供语义中心、语义概念轴、WEPA 分数、锚词诊断、跨时间稳定性诊断、语义投影和语义距离等工具。

### 5.1 `semantic_centroid(wv, words)`

功能：计算一组词的归一化语义中心向量。适合把多个词合成为一个概念、主题或原型。

参数：

- `wv`：词向量模型或兼容的 `KeyedVectors` 对象。
- `words`：词语列表。不在词表中的词会被跳过。

返回：NumPy 向量。如果所有词都不在词表中，返回零向量。

```python
centroid = ct.semantic_centroid(
    wv=wv,
    words=["commit", "persist", "focus"],
)
```

### 5.2 `generate_concept_axis(wv, poswords, negwords)`

功能：用正向锚词和负向锚词构造归一化的双极语义概念轴。该轴从负向语义极指向正向语义极，是 WEPA 的核心对象。

参数：

- `wv`：词向量模型或兼容对象。
- `poswords`：正向锚词列表，不能为空。
- `negwords`：负向锚词列表，不能为空。

返回：单位长度 NumPy 向量，等价于 `mean(poswords) - mean(negwords)` 的归一化结果。

```python
axis = ct.generate_concept_axis(
    wv=wv,
    poswords=["commit", "persist", "focus"],
    negwords=["quit", "avoid", "delay"],
)
```

### 5.3 `anchor_pole_diagnostics(wv, poswords, negwords, return_frame=False)`

功能：诊断正负锚词在词向量空间中是否形成预期的语义分离。WEPA 论文中的锚词验证逻辑是：同一语义极内部的平均余弦相似度，应高于正负语义极之间的平均余弦相似度。

参数：

- `wv`：词向量模型或兼容对象。
- `poswords`：正向锚词列表。
- `negwords`：负向锚词列表。
- `return_frame`：是否返回 pandas DataFrame；默认为 `False`，返回字典。

返回：

- `pos_within_cosine`：正向锚词内部平均余弦相似度。
- `neg_within_cosine`：负向锚词内部平均余弦相似度。
- `between_pole_cosine`：正负锚词之间平均余弦相似度。
- `n_poswords`、`n_negwords`：词表中有效锚词数量。
- `separation_expected`：是否满足内部相似度高于跨极相似度。

```python
diagnostics = ct.anchor_pole_diagnostics(
    wv=wv,
    poswords=["commit", "persist", "focus"],
    negwords=["quit", "avoid", "delay"],
    return_frame=True,
)
```

### 5.4 `semantic_axis_stability(reference_wv, comparison_wvs, poswords, negwords, ...)`

功能：诊断语义概念轴在多个词向量模型之间是否稳定，常用于年度模型、分期模型或不同语料模型的纵向可比性检查。函数会报告 WEPA 论文中使用的两个核心指标：轴方向稳定性和锚词排序一致性。

参数：

- `reference_wv`：参考词向量模型，通常是全时期模型。
- `comparison_wvs`：待比较模型，可以是列表，也可以是字典。若为字典，键会作为时期标签。
- `poswords`：正向锚词列表。
- `negwords`：负向锚词列表。
- `alignment_words`：用于 Procrustes 对齐的共享词表；若不传入，则使用共享词汇。
- `anchor_words`：用于排序一致性诊断的锚词；若不传入，则使用 `poswords + negwords`。
- `align`：是否先将比较模型对齐到参考模型；默认为 `True`。
- `return_frame`：是否返回 pandas DataFrame；默认为 `False`，返回字典列表。

返回：

- `axis_cosine`：比较模型语义轴与参考语义轴的余弦相似度。
- `anchor_spearman`：锚词在语义轴投影分数上的 Spearman 排序相关。
- `n_anchor_words`：用于排序一致性计算的有效锚词数量。
- `n_alignment_words`：用于模型对齐的共享词数量。

```python
stability = ct.semantic_axis_stability(
    reference_wv=full_period_wv,
    comparison_wvs={
        "2019": wv_2019,
        "2020": wv_2020,
        "2021": wv_2021,
    },
    poswords=["commit", "persist", "focus"],
    negwords=["quit", "avoid", "delay"],
    return_frame=True,
)
```

解释：

- `axis_cosine` 越高，说明整体语义轴方向越稳定。
- `anchor_spearman` 越高，说明锚词沿语义轴的内部排序越稳定。
- 这类诊断支持纵向可比性判断，但不等同于严格心理测量意义上的测量不变性检验。

### 5.5 `wepa(wv, text, poswords, negwords, lang="chinese", cosine=False)`

功能：使用 WEPA 给文本打分。函数会构造或读取缓存中的语义轴，清洗文本，并将有效词投影到语义轴上。

参数：

- `wv`：词向量模型或兼容对象。
- `text`：待打分文本。
- `poswords`：正向锚词列表。
- `negwords`：负向锚词列表。
- `lang`：文本预处理语言，常用 `"chinese"` 或 `"english"`。
- `cosine`：是否使用余弦相似度；默认为 `False`，返回投影长度。

返回：WEPA 分数。分数越高，表示文本越接近正向语义极；当没有可评分词语时返回 `numpy.nan`。

```python
score = ct.wepa(
    wv=wv,
    text="I will persist and focus on this goal",
    poswords=["commit", "persist", "focus"],
    negwords=["quit", "avoid", "delay"],
    lang="english",
)
```

### 5.6 `project_text(wv, text, axis, lang="chinese", cosine=False)`

功能：将文本投影到已有语义轴上。适合在同一语义轴上批量处理大量文本。

参数：

- `wv`：词向量模型或兼容对象。
- `text`：待投影文本。
- `axis`：语义轴向量，或可由 `wv.get_mean_vector()` 平均成向量的词语列表。
- `lang`：语言，常用 `"chinese"` 或 `"english"`。
- `cosine`：是否返回余弦相似度；默认为投影长度。

返回：有效词投影分数的平均值。若语义轴无效或没有有效词，返回 `numpy.nan`。

```python
axis = ct.generate_concept_axis(wv, ["commit"], ["quit"])

score = ct.project_text(
    wv=wv,
    text="commit to the goal",
    axis=axis,
    lang="english",
)
```

### 5.7 `sematic_projection(wv, words, poswords, negwords, cosine=False, return_full=True)`

功能：计算一组目标词在某条概念轴上的语义投影。函数名保留当前公共 API 中的拼写。

参数：`wv` 为词向量模型；`words` 为待投影词语；`poswords` 和 `negwords` 定义概念轴；`cosine` 控制是否返回余弦相似度；`return_full` 控制是否返回 `(word, score)`。

```python
scores = ct.sematic_projection(
    wv=wv,
    words=["mouse", "horse", "elephant"],
    poswords=["large", "big", "huge"],
    negwords=["small", "little", "tiny"],
)
```

### 5.8 `project_word(wv, a, b, cosine=False)`

功能：计算一个词、词组或概念向量在另一个词、词组或概念向量方向上的投影。

```python
score = ct.project_word(
    wv=wv,
    a="engineer",
    b=["science", "technology"],
)
```

### 5.9 `sematic_distance(wv, words1, words2)`

功能：计算两个词组平均向量之间的欧氏距离。函数名保留当前公共 API 中的拼写。

```python
distance = ct.sematic_distance(
    wv=wv,
    words1=["program", "software", "computer"],
    words2=["family", "home", "parent"],
)
```

### 5.10 `divergent_association_task(wv, words, minimum=7)`

功能：计算发散联想任务分数。分数越高，表示提交词之间平均语义距离越远。

```python
score = ct.divergent_association_task(
    wv=wv,
    words=["book", "cloud", "machine", "river", "music", "stone", "garden"],
)
```

### 5.11 `discursive_diversity_score(wv, words)`

功能：计算话语多样性分数，用于表示词语集合的语义分散程度。

```python
score = ct.discursive_diversity_score(
    wv=wv,
    words=["strategy", "market", "team", "learning"],
)
```

### 5.12 `procrustes_align(base_wv, other_wv, words=None)`

功能：使用正交 Procrustes 方法对齐两个词向量空间，常用于比较不同年份、不同语料或不同训练批次的词向量。

```python
aligned_wv = ct.procrustes_align(
    base_wv=base_wv,
    other_wv=other_wv,
)
```

注意：词向量对齐本身不能证明测量稳定性。若研究目标是纵向可比性，应进一步使用 `semantic_axis_stability()` 检查轴方向和锚词排序一致性。

## 6. LLM 模块

LLM 模块用于调用大模型执行结构化文本分析任务，例如分类、情感分析、关键词抽取、主题归纳和信息抽取。

| 函数 | 功能 | 主要参数 | 返回 |
| --- | --- | --- | --- |
| `llm(text, prompt=None, output_format=None, task=None, backend="openai", ...)` | 通用大模型结构化分析接口 | `text`：文本；`prompt`：任务提示；`output_format`：输出结构；`backend`：服务后端 | 字符串或结构化结果 |
| `analysis_by_llm(...)` | 兼容旧接口的大模型分析函数 | 文本、提示、模型参数 | 分析结果 |
| `text_analysis_by_llm(...)` | 兼容旧接口的文本分析函数 | 文本、提示、模型参数 | 分析结果 |

示例：

```python
import cntext as ct

result = ct.llm(
    text="The user reports a clear goal and strong commitment.",
    prompt="Extract the main topic and sentiment.",
    output_format={"topic": "string", "sentiment": "string"},
    task="structured_analysis",
    backend="openai",
    model_name="gpt-4o-mini",
)
```

参数说明：

- `text`：待分析文本。
- `prompt`：任务提示词；如果省略，可结合内置 `task` 使用。
- `output_format`：期望的结构化输出，例如 `{"sentiment": "string", "score": "number"}`。
- `task`：任务名称或模板类别。
- `backend`：模型服务商或兼容后端。
- `base_url`：OpenAI 兼容服务的自定义接口地址。
- `api_key`：服务所需密钥。
- `model_name`：模型名称。
- `temperature`：生成随机性；研究编码任务建议使用较低值。

结构化抽取示例：

```python
result = ct.llm(
    text="The company increased R&D investment, but short-term profitability declined.",
    prompt="Extract the firm's innovation signal and financial pressure signal.",
    output_format={
        "innovation_signal": "string",
        "financial_pressure": "string",
        "confidence": "number",
    },
    task="structured_extraction",
    backend="openai",
    model_name="gpt-4o-mini",
    temperature=0,
)
```

使用 LLM 进行研究时，应记录模型名称、服务商、提示词、温度参数和运行日期，因为模型版本和输出行为可能随时间变化。

批量分析时，建议保存原始文本、提示词版本、模型名称、输出结果和解析状态，方便后续审计和复现。

内置提示词模板可作为起点，但不应直接视为已经验证的测量工具。正式研究中应使用人工标注样本或基准数据检验提示词表现。

## WEPA 锚词词典格式

WEPA 锚词词典应清楚记录构念名称、理论定义、正负语义极、锚词来源和审查信息。

```yaml
construct: goal_commitment
description: Toy anchors for demonstrating a goal commitment semantic axis.
positive_pole:
  label: high_commitment
  words:
    - commit
    - persist
    - focus
negative_pole:
  label: low_commitment
  words:
    - quit
    - avoid
    - delay
validation:
  theory_source: Goal-setting theory
  expert_reviewed: true
  notes: Replace toy anchors before empirical use.
```

建议流程：

1. 从理论定义出发确定构念及其维度。
2. 为每个维度定义正向和负向语义极。
3. 收集候选锚词，并结合领域语料检查词义。
4. 使用专家审查和 `anchor_pole_diagnostics()` 检查锚词分离度。
5. 在纵向研究中使用 `semantic_axis_stability()` 检查跨时间稳定性。
6. 再将 WEPA 分数用于描述、预测或回归分析。

## 负责任使用

cntext 和 WEPA 面向研究用途。使用时应注意：

- 文本分数是语言指标，不是个体心理状态的直接观测。
- 词典和锚词具有语境依赖性，不能机械迁移到新平台或新文化环境。
- 社交媒体、评论、年报等文本可能包含隐私、选择偏差和表达偏差。
- LLM 输出需要记录模型版本和提示词，并进行人工核查。
- 面向个人层面的决策应用需要额外的伦理审查、透明度和安全机制。

## 文档

Sphinx 文档位于 [docs/](docs/)。常用入口：

- 项目介绍：[docs/intro.md](docs/intro.md)
- 安装说明：[docs/install.md](docs/install.md)
- 快速开始：[docs/quickstart.md](docs/quickstart.md)
- IO 模块：[docs/io.md](docs/io.md)
- 统计模块：[docs/stats.md](docs/stats.md)
- 模型与词向量：[docs/model.md](docs/model.md), [docs/embeddings.md](docs/embeddings.md)
- 语义投影与 WEPA：[docs/mind.md](docs/mind.md), [docs/wepa.md](docs/wepa.md)
- LLM 工具：[docs/llm.md](docs/llm.md)
- 绘图模块：[docs/plot.md](docs/plot.md)
- 引用说明：[docs/cite.md](docs/cite.md)

## 引用

cntext 项目引用：

```bibtex
@software{cntext,
  author = {Deng, Xudong},
  title = {cntext: Text Analysis for Computational Social Science},
  url = {https://github.com/hiDaDeng/cntext}
}
```

WEPA 论文引用：

```bibtex
@article{deng2026measuring,
  title={Measuring Psychological Constructs from Social Media Text Using the Word Embedding Projection Approach},
  author={Deng, Xudong and Li, Yijun},
  journal={Behavioral Sciences},
  volume={16},
  number={5},
  pages={762},
  year={2026},
  doi={10.3390/bs16050762}
}
```

## 许可证

本项目采用 [MIT License](LICENSE)。
