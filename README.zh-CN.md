# gram-recall

面向 **中文/CJK** 文本的零嵌入稀有 gram 关键词召回与重排 —— 只靠标准库，从一长段历史（对话、事件日志、笔记）里捞出那几条相关项。

- **零依赖、零嵌入、零模型**：纯 `re` + `dataclasses`。离线、确定性、随处可跑。
- **为中文而生**：在 CJK 汉字连续段上滑动 2/3 字窗口取 gram —— 无需分词器、不依赖任何分词方案。
- **宁漏勿误**：查询侧停用表 + 语料侧文档频率（df）过滤压制常见 gram；分数下限保证「弱匹配返回空」而非塞进一条假记忆。
- **合并同池、单一排序**：所有候选文档同池打分，来源永远压不过相关度。

抽取自一套生产级角色扮演平台的情景召回子系统，在那里它是**主**检索路径：7.7 万条事件的嵌入覆盖率仅 0.65%（嵌入服务地区受限、几乎无人配置 BYOK embedder），确定性关键词兜底承载着真实流量。

## 安装

```bash
pip install gram-recall
```

需要 Python 3.10+，无运行时依赖。

## 快速上手

```python
from gram_recall import recall

docs = [
    "很久以前我把祖传的银怀表交给菲奥娜保管,叮嘱她别打开表盖",
    "今天天气不错,我们在集市上闲逛",
    "康拉德在石桥渡提起了纹章的来历",
]

hits = recall("我想起交给菲奥娜的那块银怀表", docs, top_k=3)
for h in hits:
    print(h.score, h.id, h.excerpt)
# 12 0 很久以前我把祖传的银怀表交给菲奥娜保管,叮嘱她别打开表盖
```

（只有文档 0 过阈 —— 天气闲聊和纹章那句与查询没有共同的稀有 gram，压根不返回。）

`recall` 返回一列 `ScoredDoc`，分高在前。每项带调用方给的文档 `id`、命中的 `text`、整数 `score`、贡献分数的 `matched_grams`，以及（除非传 `with_excerpt=False`）围绕首个匹配点截取的 `excerpt`。

### 自带 id

文档可以是裸字符串（id 即列表下标），也可以是 `(id, text)` 二元组，id 任意：

```python
docs = [
    (1001, "康拉德在石桥渡提起了纹章的来历"),
    (1002, "无关紧要的日常对话"),
]
hits = recall("康拉德和石桥渡的纹章", docs)
assert hits[0].id == 1001
```

### 自行拼接字段

库对每个文档只搜索**一个**文本串 —— 放什么由你决定。要让一条结构化记录的多个字段都可被搜索，自己拼起来：

```python
def flatten(event: dict) -> str:
    parts = [event["summary"]]
    if event.get("location"):
        parts.append(event["location"])
    parts.extend(event.get("participants", []))
    return " ".join(parts)

docs = [(e["id"], flatten(e)) for e in events]
hits = recall(query, docs)
```

## API

| 函数 | 签名 | 说明 |
| --- | --- | --- |
| `grams` | `grams(text, *, config=DEFAULT_CONFIG) -> set[str]` | 在每段 CJK 连续字上滑窗取 2/3 字 gram，去停用表。 |
| `score` | `score(query, docs, *, config=DEFAULT_CONFIG) -> list[ScoredDoc]` | 所有文档同池按稀有 gram 重叠打分。无一过阈则为空。 |
| `recall` | `recall(query, docs, *, top_k=5, with_excerpt=True, config=DEFAULT_CONFIG) -> list[ScoredDoc]` | 取 `score` 的前 `top_k`，并补上摘录。 |
| `excerpt` | `excerpt(text, query, *, window=None, config=DEFAULT_CONFIG) -> str` | 围绕首个（先最长、再字典序最小）命中 gram 截取一段文本。 |

`ScoredDoc` 是 frozen dataclass：`id`、`text`、`score`、`matched_grams: tuple[str, ...]`、`excerpt: str | None`。

## 打分原理

1. **查询 gram**：在查询文本每段 CJK 连续字上滑动 2、3 字窗口；去掉停用表里的 gram（高频功能词）。gram 绝不跨越拉丁/标点/emoji 边界。
2. **文档频率过滤（穷人版 IDF）**：出现在超过 `df_ratio`（默认 25%）语料中的 gram 不携带区分信息，忽略。上限有 `df_cap_floor`（默认 2）兜底，小语料不会被过度过滤。
3. **单文档分数**：命中 gram 去重后按长度求和。被更长命中 gram 内嵌的 gram**不重复计分** —— 命中「康拉德」（3）会吸收其「康拉」「拉德」，分数是 3，不是 3+2+2。
4. **下限**：只有分数 ≥ `score_floor`（默认 3）的文档才返回。于是单个二字 gram（分 2）永不召回，而单个三字 gram（典型人名长度）可以。**低于下限即返回空**：这是一个宁可什么都不说、也不冒出一条假匹配的召回系统。
5. **排序**：按分数降序；并列按输入顺序（靠前的文档优先 —— 把你最想要的文档放前面）。整条流水线在不同进程/hash seed 下结果一致。

## 何时该用（何时不该）

**该用**：需要 CJK 召回但无法/不愿跑嵌入 —— 离线或隐私受限部署、绝大多数永远不会被嵌入的长尾语料、语义路径下面的确定性兜底、或廉价的一遍粗筛。

**改用嵌入**：需要同义/复述匹配时（这里是字面 gram 重叠，连不起「医生」和「大夫」）；文本以非 CJK 为主时（拉丁文字有词边界，经典分词版 BM25/TF-IDF 更合适）；召回比精确更重要时（本设计刻意丢弃弱匹配）。

## 调参

所有阈值都在 frozen `Config` 上，用 `dataclasses.replace` 覆盖后传入：

```python
from dataclasses import replace
from gram_recall import DEFAULT_CONFIG, recall
import re

cfg = replace(
    DEFAULT_CONFIG,
    score_floor=2,                                   # 允许单个二字 gram
    df_ratio=0.5,                                    # 保留出现于 ≤50% 语料的 gram
    stop_grams=DEFAULT_CONFIG.stop_grams | {"魔王"},  # 加一个领域停用词
    cjk_pattern=re.compile(r"[぀-ヿ一-鿿]{2,}"),      # 连假名一起覆盖
)
hits = recall(query, docs, config=cfg)
```

默认 `cjk_pattern` 只匹配基本 CJK 统一表意文字区（U+4E00–U+9FFF）；要覆盖 CJK 扩展 A/B、假名或谚文，自行传入。

## 许可

MIT —— 见 [LICENSE](LICENSE)。Copyright (c) 2026 Stellatrix Labs。
