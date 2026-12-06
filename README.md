# 本工具的目的：从 Iwara_MMD_all 数据集精确取「某一条指定名字的视频」  

由于先前i站闭站，很大一部分视频在主站缺失，这极大影响了机器学习研究数据集质量，所幸前人已对那时期的视频进行了留档：

数据集主页：<https://huggingface.co/datasets/AnimeFans/Iwara_MMD_all>  

但是此数据集有个重大缺陷，不能精确下载特定视频  

精确下载视频可以更好地优化数据集，方便机器学习使用，本脚本的目的就是如此

## 为什么不能直接下载单个视频

仓库里**没有单独的视频文件**。视频按月打包成 `.tar`：

```
2024/2024-06/part1.tar   ~11GB
2024/2024-06/part2.tar   ~12GB
...                       (2024-06 一共 62 个 part, 723GB)
```

同目录下的 `part1`（无扩展名）是 0 字节占位标记，真正的数据在 `partN.tar`。
所以 `huggingface-cli download --include "2024/2024-06/[Wife]_xxx.mp4"` 什么也匹配不到——
文件名只存在于 tar 内部。

## 原理：只读 tar 的「目录索引」，再只下目标那一段字节

tar 是流式格式：每个成员前有一个 512 字节 header（记着文件名和长度）。
用 HTTP `Range` 请求只读这些 header，就能在**不下 10GB 的前提下**拿到
「文件在哪个 part、在 part 内第几个字节、多长」，然后只 Range 下载那一段。

本仓库 [iwara_tar.py](iwara_tar.py) 就是干这个的，已实测跑通。

## 三步流程

请在下载时使用代理

```bash
pip install requests      # 0) 安装所需三方库
# 1) 首次运行会把全站文件名目录（目录一览.txt，14MB / 230,173 个文件名）缓存到 cache/
python3 iwara_tar.py search "yandere"        # 2) 先用关键词找到确切文件名（注意大小写和符号）

python3 iwara_tar.py find "Kiss_of_the_yandere"   # 3) 只读 header 定位：输出 part / 字节偏移 / 大小

python3 iwara_tar.py get  "Kiss_of_the_yandere" -o out   # 4) 只下载那一段字节
```

实测输出：

```
[匹配] 1 个文件名：
   2014-03  Kiss_of_the_yandere.mp4
[探测] 2014-03: 1 个 part，候选 part1（首文件 'DARE_2_BARE.mp4'）
[命中] 2014-03 part1 偏移 56658944 大小 41.2 MB
[完成] out/Kiss_of_the_yandere.mp4  41.2 MB  用时 6.6s
```

提取出的 mp4 用 `ffprobe` 验证正常：`h264 / 1920x1080 / 30.7s / 41,161,026 B`，
和 tar header 里记录的长度完全一致。同一条流程也验证过 2024-06 的
261MB/1080p 文件（在 15.7GB 的 part31 里，偏移 12,705,997,312）。  

若已经确定视频存在，可以跳过find步骤，直接get

## 命令一览

| 命令 | 作用 |
|---|---|
| `months` | 列出全部 136 个月份目录、各月 part 数与体积 |
| `search <关键词>` | 在 23 万个文件名里模糊搜（可加 `--month 2024-06`） |
| `list 2024-06 --filter xxx` | 列出某月文件名 |
| `find <名字> [--month] [--exact]` | 定位：月份 / part / 偏移 / 大小（不下数据） |
| `get <名字> -o 目录 [--month] [--exact] [--all]` | 定位并只下载该文件 |
| `batch -f list.txt -o 目录 --jobs 3` | 按清单批量精确取（一行一个文件名） |
| `index 2024-06 [--jobs 8]` | 导出某月全部成员的完整索引 JSON（并行扫 tar，2025-02 约 17 分钟） |
| `deepsearch <词> --month M` | 在 tar 索引里搜（catalog 不可信时用这个，唯一权威） |
| `meta <词> --month M` | 查元数据库：标题 / iwara id / 原始大小 / 时长 / 作者，并核对它在不在数据集里、若不在则给出失败原因 |
| `audit M` | 该月完整性体检：元数据条数 vs tar 成员数 vs 失败清单，列出真正缺失的条目 |

## 名字匹配规则（防止取错样本）

做数据集时，「取错一条」比「报错」麻烦得多，所以匹配是**严格优先 + 有歧义就拒绝**：

1. **精确同名优先**：输入 `Reimu` 或 `Reimu.mp4`，只接受去掉扩展名后恰好等于 `Reimu` 的文件；
   名字里含 Reimu 的（如 `0_G_Love_-_Reimu_Hakurei_RB.mp4`）一律忽略。
2. **没有精确同名**时，才退回不区分大小写的子串匹配，并打印 `[注意] 退回子串匹配`。
3. **子串命中多个** → 直接报错退出，要求 `--month` 或更完整的名字
4. **精确同名出现在多个月份**（例：`Reimu.mp4` 在 2016-09 / 2018-12 / 2025-02 各有一条）→
   把三处都列出来，`get` 在未加 `--month` 精确下载或 `--all` 全部下载前不下载。

```bash
python3 iwara_tar.py find Reimu --month 2025-02
# [精确] 「Reimu」同名文件 1 个（已忽略 9 个名字里含该词的文件）
# [命中] 2025-02 part23 偏移 4352538112 大小 27.2 MB

python3 iwara_tar.py get Reimu            # 三个月都有 Reimu.mp4 → 列出后拒绝下载
python3 iwara_tar.py get Reimu --exact --month 2025-02 -o out
```

`--exact`：连退回子串都不允许，只认完全同名（清单里名字写错时会立刻失败而不是猜）。

## 「元数据里有、数据集里没有」怎么处理

两个仓库的分工：

| | 路径 | 内容 |
|---|---|---|
| 数据仓库 `AnimeFans/Iwara_MMD_all` | `年/年-月/partN.tar` | 真正的 mp4（~10GB/包） |
| 元数据库 `ACCA225/iwara_metadata` | `upload/年-月.tar` | 每月一个 ~13MB 的 tar，内含 `<标题>.json`（id / 标题 / 文件大小 / 时长 / 作者 / 标签） |

元数据通常比数据多几条——差额来自归档时的下载失败，原目录里的
`failed_downloads.json` 也被一起打进 tar，里面记着原因。

这类视频**能搜到元数据，但文件本身没有归档**，本仓库取不到；只能拿 id 回 Iwara
原站（若仍在线）。而 `catalog`（`目录一览.txt`）与 tar 内容是一致的——2025-02 两边
都是 4502 个 mp4，所以「catalog 没有」=「数据集里没有」，不是清单漏了。

`meta` 的匹配口径：先用「标题去符号后与文件名比对」，再退到「文件大小 ±0.2%」，
因为归档时 mp4 容器被重写过（两者常差 60 字节），单看大小会误判。

## 网络与速度

- 国内建议使用代理服务。如果自行寻找镜像站，请在`ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")`更换网址
- 下载按分段并发（16 段），实测 ~2MB/s 单文件；慢的话把 `download()` 的
  `threads` 调到 32 再试。
- 定位阶段很快：62 个 part 的月份约 80 秒（读了约 70 个 header + 62 个 1KB 探测）。

## 不知道确切文件名？

- 全站文件名清单：仓库根目录 `目录一览.txt`（脚本已自动缓存为 `cache/catalog.txt`）。
- 元数据（标题 / 作者 / 点赞 / 时长 / 尺寸 / 原始文件大小 / iwara 视频 id）：
  <https://huggingface.co/datasets/ACCA225/iwara_metadata>，
  `classification/年-月/标题.json`。注意这里的命名用的是 **title**，
  和 tar 里的 mp4 文件名（由 title 清洗而来）不一定逐字相同——用 `file.size`
  或 `id` 交叉核对最稳。


## License

本脚本仅优化机器学习数据集质量使用，不得用作其他用途，使用脚本下载视频时脚本作者不承担任何版权纠纷责任，请在视频下载后24小时内删除。所有视频内容的版权归其在 Iwara.tv 上的原始创作者所有。使用这些视频时，请遵守当地相关版权法律和 Iwara.tv 网站的用户协议，不得用作任何违法用途。
