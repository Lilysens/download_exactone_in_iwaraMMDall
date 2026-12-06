#!/usr/bin/env python3
"""Iwara_MMD_all：按"视频文件名"精确取单个文件。

数据集的视频不是独立文件，而是按月打成 ~10GB 的 partN.tar。
本工具用 HTTP Range 只读 tar 的头部索引块，定位目标文件在哪个 part、在 part 内的
字节偏移，然后只 Range 下载那一段字节 —— 不用下 10GB。

子命令：
  months                     列出仓库里所有月份目录 -> part 数量/大小
  find  <名字片段> [--month] 定位文件名（大小写不敏感的子串匹配），输出 part/偏移/大小
  get   <名字片段> [--month] [-o DIR]   定位并只下载该文件
  index <月份> [-o FILE]     导出该月所有 part 的完整成员索引（JSON，便于批量）
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

REPO = "AnimeFans/Iwara_MMD_all"
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
BASE = f"{ENDPOINT}/datasets/{REPO}/resolve/main"
API = f"{ENDPOINT}/api/datasets/{REPO}"
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
BLOCK = 512


# ---------- 基础设施 ----------

def session():
    s = requests.Session()
    s.headers["User-Agent"] = "iwara-tar/1.0"
    return s


def repo_tree():
    """分页拉全仓库文件列表，返回 {月份路径: {'parts': {n: size}}}"""
    cachef = os.path.join(CACHE, "tree_all.json")
    if os.path.exists(cachef):
        raw = json.load(open(cachef))
        return {d: {"parts": {int(k): v for k, v in m["parts"].items()}} for d, m in raw.items()}
    s = session()
    out, url = [], f"{API}/tree/main?recursive=true&limit=1000"
    while url:
        r = s.get(url, timeout=60)
        r.raise_for_status()
        out += r.json()
        link = r.headers.get("Link", "")
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    tree = {}
    for e in out:
        p = e["path"]
        if p.endswith(".tar"):
            month_dir = os.path.dirname(p)
            n = int(re.search(r"part(\d+)\.tar$", p).group(1))
            tree.setdefault(month_dir, {"parts": {}})["parts"][n] = e.get("size", 0)
    os.makedirs(CACHE, exist_ok=True)
    json.dump(tree, open(cachef, "w"))
    return tree





def catalog():
    """解析根目录 目录一览.txt -> {月份: [文件名]}"""
    cachef = os.path.join(CACHE, "catalog.txt")
    if not os.path.exists(cachef):
        os.makedirs(CACHE, exist_ok=True)
        r = session().get(f"{BASE}/%E7%9B%AE%E5%BD%95%E4%B8%80%E8%A7%88.txt", timeout=300)
        r.raise_for_status()
        open(cachef, "wb").write(r.content)
    months, cur = {}, None
    for line in open(cachef, encoding="utf-8"):
        m = re.match(r"^[├└│─\s]*([0-9]{4}-[0-9]{2})/?\s*$", line.rstrip("\n"))
        if m and not m.group(1) in months:
            cur = m.group(1)
            months.setdefault(cur, [])
            continue
        m = re.match(r"^[├└│─\s]*(.+?)\s*$", line.rstrip("\n"))
        if m and cur and m.group(1).endswith(".mp4"):
            months[cur].append(m.group(1))
    return months


def month_dir(tree, month):
    for d in tree:
        if os.path.basename(d) == month:
            return d
    raise SystemExit(f"仓库里找不到月份目录 {month}")


# ---------- tar 结构解析 ----------

def read_range(s, url, start, length):
    r = s.get(url, headers={"Range": f"bytes={start}-{start + length - 1}"}, timeout=120)
    if r.status_code not in (200, 206):
        raise IOError(f"range 请求失败 {r.status_code} {url}")
    return r.content


def read_range_single(url, start, length):
    r = session().get(url, headers={"Range": f"bytes={start}-{start + length - 1}"}, timeout=120)
    r.raise_for_status()
    return r.content


def parse_header(h):
    """解析 512 字节 tar header；返回 (name, size, typeflag)"""
    name = h[0:100].split(b"\0", 1)[0]
    size = h[124:136].split(b"\0", 1)[0].strip()
    typ = h[156:157] or b"0"
    try:
        size = int(size, 8)
    except ValueError:
        return None
    # prefix 字段（ustar）
    if h[257:263] == b"ustar\0" or h[257:263].startswith(b"ustar"):
        prefix = h[345:500].split(b"\0", 1)[0]
        if prefix:
            name = prefix + b"/" + name
    return name.decode("utf-8", "replace"), size, typ


def iter_members(s, url, total_size, start=0, chunk=16 << 10):
    """只读取头部块，逐个产出 (name, data_offset, size, next_offset)。

    为减少请求数：每次预取 chunk 字节，在缓冲区内连续解析；
    数据段远大于缓冲，所以每个成员平均 ~1 次请求。
    """
    off = start
    buf = b""
    buf_start = off
    long_name = None
    while off < total_size:
        rel = off - buf_start
        if rel < 0 or rel + BLOCK > len(buf):
            buf = read_range(s, url, off, min(chunk, total_size - off))
            buf_start = off
            rel = 0
            if len(buf) < BLOCK:
                return
        hdr = buf[rel:rel + BLOCK]
        if hdr == b"\0" * BLOCK:  # 归档结束（可能有后续零块）
            return
        parsed = parse_header(hdr)
        if not parsed:
            return
        name, size, typ = parsed
        data_off = off + BLOCK
        nxt = data_off + ((size + BLOCK - 1) // BLOCK) * BLOCK
        if typ == b"L":  # GNU long name：下一块 header 的 name 被覆盖
            long_name = read_range(s, url, data_off, size).split(b"\0", 1)[0].decode("utf-8", "replace")
        elif typ in (b"x", b"g"):  # PAX：跳过
            long_name = long_name
        elif typ in (b"5", b"0", b"7", b"\0"):
            if long_name:
                name, long_name = long_name, None
            yield name, data_off, size, nxt
        off = nxt


def members_of_part(s, url, total_size):
    return list(iter_members(s, url, total_size))


# ---------- 定位 ----------

def find_parts(tree, month):
    return tree[month_dir(tree, month)]["parts"]


def _key(s):
    """packer 用字节序（C locale）排序，比较也用字节序，不能用 lower()"""
    return s.encode("utf-8", "surrogateescape")


def _normkey(x):
    """把标题/文件名归一成可比较的键：只保留字母数字与 CJK，去掉空白/符号/emoji。

    归档时文件名由标题清洗而来（空格→_、非法字符删除、emoji 常被抹掉），
    所以必须抹平这些差异再比，否则会误判成"数据集里没有"。
    """
    return re.sub(r"[^0-9a-z\u3040-\u30ff\u3400-\u9fff]+", "", x.lower())


def stem(n):
    """去掉 .mp4 的纯名字"""
    return os.path.splitext(os.path.basename(n))[0]


def probe_month(tree, mo, threads=24):
    """读取每个月每个 part 的第一个成员名（1KB Range），缓存到 cache/"""
    cachef = os.path.join(CACHE, f"probe_{mo}.json")
    if os.path.exists(cachef):
        d = json.load(open(cachef))
        return {int(k): v for k, v in d.items()}
    parts = find_parts(tree, mo)
    mdir = month_dir(tree, mo)
    s = session()

    def first_name(k):
        url = f"{BASE}/{mdir}/part{k}.tar"
        try:
            buf = read_range(s, url, 0, 1024)
        except Exception:
            return k, ""
        if buf[156:157] == b"L" or buf[:100].startswith(b"././@LongLink"):
            pr = parse_header(buf[:BLOCK])
            if pr:
                return k, read_range(s, url, BLOCK, pr[1]).split(b"\0", 1)[0].decode("utf-8", "replace")
        pr = parse_header(buf[:BLOCK])
        return k, (pr[0] if pr else "")

    with ThreadPoolExecutor(threads) as ex:
        f = dict(ex.map(first_name, sorted(parts)))
    os.makedirs(CACHE, exist_ok=True)
    json.dump({str(k): v for k, v in f.items()}, open(cachef, "w"), ensure_ascii=False)
    return f


def scan_part(url, total_size, n):
    """在单个 part 内按名字找成员；名字升序，越过即可提前停"""
    s = session()
    tn = _key(n)
    for name, doff, size, _ in iter_members(s, url, total_size):
        bn = os.path.basename(name)
        if bn == n:
            return bn, doff, size
        if _key(bn) > tn:
            return None
    return None


def _match_hits(months, name_sub, month):
    """把用户输入解析成候选文件名列表。

    - 输入 'Reimu' 或 'Reimu.mp4'：优先「去掉扩展名后完全相等」的匹配（strict）
    - 完全同名不存在时才退回子串匹配（fuzzy）
    """
    q = name_sub.strip()
    tgt = q.lower()
    tstem = stem(tgt) if tgt.endswith(".mp4") else tgt
    strict, fuzzy = [], []
    for mo, names in months.items():
        if month and mo != month:
            continue
        for n in names:
            if stem(n).lower() == tstem:
                strict.append((mo, n))
            elif tgt in n.lower():
                fuzzy.append((mo, n))
    return strict, fuzzy


def locate(name_sub, month=None, tree=None, months=None, verbose=True, exact=False):
    """返回 [(月份, part, 文件名, 数据偏移, 大小, part 大小, url)]

    安全策略（做数据集时宁可报错也不要给错文件）：
      1. 优先精确同名（stem 相等）；
      2. 没有精确同名时，若子串命中多个 / 多个 part，直接报错要求 --month 或更精确的名字；
      3. 只有唯一候选才自动继续。
    """
    tree = tree or repo_tree()
    months = months or catalog()
    strict, fuzzy = _match_hits(months, name_sub, month)
    if not strict and not fuzzy:
        raise SystemExit(f"目录一览里没有匹配 {name_sub!r} 的视频。\n"
                         f"提示：若它只在元数据库（ACCA225/iwara_metadata）里有、目录里没有，"
                         f"说明归档时下载失败，用 `meta <关键词> --month 年-月` 查原因。")

    if strict:
        hits = strict
        if verbose:
            print(f"[精确] 「{stem(name_sub)}」同名文件 {len(strict)} 个"
                  + (f"（已忽略 {len(fuzzy)} 个名字里含该词的文件）" if fuzzy else ""))
    else:
        hits = fuzzy
        if exact:
            raise SystemExit(f"没有完全同名的「{stem(name_sub)}」；相近的有 {len(fuzzy)} 个：\n"
                             + "\n".join(f"   {mo}  {n}" for mo, n in fuzzy[:15]))
        if verbose:
            print(f"[注意] 没有完全同名的「{stem(name_sub)}」，退回子串匹配：{len(hits)} 个候选")

    if verbose:
        for mo, n in hits[:15]:
            print(f"   {mo}  {n}")
        if len(hits) > 15:
            print("   ...")

    if not strict and not exact and len(hits) > 1:
        raise SystemExit("子串匹配到多个文件，为避免取错，请改用 --month 限定月份，"
                         "或给出更完整的文件名（加 --exact 强制要求完全同名）")

    results = []
    for mo, n in hits:
        parts = find_parts(tree, mo)
        mdir = month_dir(tree, mo)
        firsts = probe_month(tree, mo)
        fb = {k: os.path.basename(v) for k, v in firsts.items() if v}
        ks = sorted(fb)
        below = [k for k in ks if _key(fb[k]) <= _key(n)]
        k0 = below[-1] if below else ks[0]
        order = [k0]
        for d in (1, -1, 2, -2):                      # 排序边界兜底
            if k0 + d in fb:
                order.append(k0 + d)
        if verbose:
            print(f"[探测] {mo}: {len(parts)} 个 part，候选 part{k0}（首文件 {fb[k0]!r}）")
        for k in order:
            url = f"{BASE}/{mdir}/part{k}.tar"
            got = scan_part(url, parts[k], n)
            if got:
                bn, doff, size = got
                results.append((mo, k, bn, doff, size, parts[k], url))
                if verbose:
                    print(f"[命中] {mo} part{k} 偏移 {doff} 大小 {size / 1e6:.1f} MB")
                break
    if not results:
        raise SystemExit("在候选 part 内没有找到该文件（可能 tar 内名字与目录一览略有差异）")
    return results


def download(url, offset, size, out_path, threads=16, chunk=16 << 20):
    """Range 分段并发下载单个成员"""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    nseg = max(1, min(threads, (size + chunk - 1) // chunk))
    seg = (size + nseg - 1) // nseg
    parts = [None] * nseg
    err = []

    def worker(i):
        a = offset + i * seg
        b = min(offset + size, a + seg)
        for attempt in range(4):
            try:
                s = session()
                r = s.get(url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=600)
                r.raise_for_status()
                if len(r.content) != b - a:
                    raise IOError(f"分片长度不符 {len(r.content)} != {b - a}")
                parts[i] = r.content
                return
            except Exception as e:  # noqa
                if attempt == 3:
                    err.append(e)
                time.sleep(1.5 * (attempt + 1))

    t0 = time.time()
    with ThreadPoolExecutor(nseg) as ex:
        list(ex.map(worker, range(nseg)))
    if err:
        raise SystemExit(f"下载失败: {err[0]}")
    data = b"".join(parts)
    if len(data) != size:
        raise SystemExit(f"大小不符: 期望 {size}, 得到 {len(data)}")
    tmp = out_path + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, out_path)
    print(f"[完成] {out_path}  {size / 1e6:.1f} MB  用时 {time.time() - t0:.1f}s")


# ---------- CLI ----------

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("months")

    p = sub.add_parser("search")
    p.add_argument("kw")
    p.add_argument("--month")

    p = sub.add_parser("list")
    p.add_argument("month")
    p.add_argument("--filter", default="")

    p = sub.add_parser("find")
    p.add_argument("name")
    p.add_argument("--month")
    p.add_argument("--exact", action="store_true", help="只接受去掉扩展名后完全同名的文件")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("get")
    p.add_argument("name")
    p.add_argument("--month")
    p.add_argument("--exact", action="store_true", help="只接受去掉扩展名后完全同名的文件")
    p.add_argument("--all", action="store_true", help="同名文件存在于多个月份时全部下载")
    p.add_argument("-o", "--out", default="out")

    p = sub.add_parser("batch")
    p.add_argument("-f", "--file", required=True)
    p.add_argument("--month")
    p.add_argument("--exact", action="store_true")
    p.add_argument("-o", "--out", default="out")
    p.add_argument("--jobs", type=int, default=2)

    p = sub.add_parser("index")
    p.add_argument("month")
    p.add_argument("-o", "--out")
    p.add_argument("--jobs", type=int, default=8)

    p = sub.add_parser("meta")
    p.add_argument("kw", nargs="?", default="")
    p.add_argument("--month", required=True)
    p.add_argument("--all", action="store_true", help="列出该月全部元数据")

    p = sub.add_parser("audit")
    p.add_argument("month")

    p = sub.add_parser("deepsearch")
    p.add_argument("kw")
    p.add_argument("--month", required=True)
    p.add_argument("--jobs", type=int, default=8)

    a = ap.parse_args()
    tree = repo_tree()

    if a.cmd == "months":
        for d in sorted(tree):
            ps = tree[d]["parts"]
            gb = sum(ps.values()) / 1e9
            print(f"{os.path.basename(d):9s} {len(ps):3d} parts  {gb:8.1f} GB  {d}")
        return

    if a.cmd in ("search", "list"):
        months = catalog()
        kw = (a.kw if a.cmd == "search" else a.filter).lower()
        n = 0
        for mo, names in sorted(months.items()):
            if a.month and mo != a.month:
                continue
            for x in names:
                if kw in x.lower():
                    print(f"{mo}  {x}")
                    n += 1
        print(f"# 共 {n} 条", file=sys.stderr)
        return

    if a.cmd == "batch":
        names = [l.strip() for l in open(a.file, encoding="utf-8")
                 if l.strip() and not l.strip().startswith("#")]
        todo = []
        for nm in names:
            try:
                r = locate(nm, a.month, tree=tree, verbose=False, exact=a.exact)
                todo.append(r[0])
                print(f"[定位] {r[0][2]}  {r[0][4] / 1e6:.1f} MB")
            except SystemExit as e:
                print(f"[跳过] {nm}: {e}")
        err = []

        def one(t):
            mo, k, name, doff, size, total, url = t
            try:
                download(url, doff, size, os.path.join(a.out, name))
            except SystemExit as e:
                err.append((name, e))

        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(one, todo))
        print(f"# 完成 {len(todo) - len(err)}/{len(todo)}")
        for nm, e in err:
            print("  失败", nm, e)
        return

    if a.cmd in ("meta", "audit"):
        import tarfile
        mo = a.month

        def meta_tar():
            f = os.path.join(CACHE, f"meta_{mo}.tar")
            if not os.path.exists(f):
                url = f"{ENDPOINT}/datasets/ACCA225/iwara_metadata/resolve/main/upload/{mo}.tar"
                r = session().get(url, timeout=300)
                r.raise_for_status()
                open(f, "wb").write(r.content)
                print(f"# 已缓存元数据 {f}", file=sys.stderr)
            return f

        def load_all():
            out = []
            with tarfile.open(meta_tar()) as tf:
                for m in tf.getmembers():
                    if not m.name.endswith(".json") or not m.isfile():
                        continue
                    try:
                        d = json.load(tf.extractfile(m))
                    except Exception:
                        continue
                    out.append(d)
            return out

        def idx():
            f = os.path.join(CACHE, f"index_{mo}.json")
            return json.load(open(f)) if os.path.exists(f) else None

        def failed_map(ix):
            """从 tar 里读 failed_downloads.json -> {json 文件名: 记录}"""
            if not ix:
                return {}
            m = [x for x in ix if x["name"] == "failed_downloads.json"]
            if not m:
                return {}
            x = m[0]
            mdir = month_dir(tree, mo)
            url = f"{BASE}/{mdir}/part{x['part']}.tar"
            txt = read_range_single(url, x["offset"], x["size"])
            try:
                items = json.loads(txt)
            except Exception:
                return {}
            return {os.path.basename(i.get("json_file", "")): i for i in items}

        recs = load_all()
        ix = idx()
        fm = failed_map(ix)
        import collections
        size_map = collections.defaultdict(list)
        name_map = {}
        for x in (ix or []):
            size_map[x["size"]].append(x)
            name_map[_normkey(stem(x["name"]))] = x

        import bisect
        sizes_sorted = sorted((x["size"], i) for i, x in enumerate(ix or []))

        def lookup(d):
            hit = name_map.get(_normkey(d.get("title") or ""))
            if hit:
                return hit, "名字匹配"
            sz = (d.get("file") or {}).get("size")
            if not sz:
                return None, ""
            tol = max(4096, int(sz * 0.002))
            lo = bisect.bisect_left(sizes_sorted, (sz - tol, -1))
            while lo < len(sizes_sorted) and sizes_sorted[lo][0] <= sz + tol:
                x = (ix or [])[sizes_sorted[lo][1]]
                if os.path.splitext(x["name"])[1] == ".mp4":
                    return x, f"大小匹配（差 {abs(x['size'] - sz)} B）"
                lo += 1
            return None, ""
        if a.cmd == "audit":
            print(f"{mo}: 元数据 {len(recs)} 条 | tar 成员 {len(ix) if ix else '未索引'} | "
                  f"失败清单 {len(fm)} 条")
            if ix:
                miss = [d for d in recs if lookup(d)[0] is None]
                print(f"  元数据有但 tar 里按大小找不到的：{len(miss)} 条")
                for d in miss[:10]:
                    print(f"    {d.get('title')!r} id={d.get('id')}")
            return

        kw = a.kw.lower()
        shown = 0
        names = {x["name"]: x for x in ix} if ix else {}
        for d in recs:
            title = (d.get("title") or "")
            if not a.all and kw not in title.lower() and kw not in (d.get("slug") or "").lower():
                continue
            f = d.get("file") or {}
            sz = f.get("size")
            hit = lookup(d) if ix else (None, "")
            if hit[0]:
                h = hit[0]
                where = f"已在数据集 part{h['part']} 内：{h['name']}（{h['size'] / 1e6:.1f} MB，{hit[1]}）"
            elif ix:
                fr = fm.get(os.path.basename(f"{title}.json"))
                where = (f"不在数据集里｜失败原因：{fr['reason']}" if fr
                         else "不在数据集里（未被归档）")
            else:
                where = f"未知（该月尚未建索引，先跑 index {mo}）"
            print(f"title={title!r}  id={d.get('id')}  元数据大小={f.get('size')}  "
                  f"时长={f.get('duration')}s  作者={(d.get('user') or {}).get('name')}")
            print(f"   {where}")
            print(f"   https://www.iwara.tv/video/{d.get('id')}")
            shown += 1
        if not shown:
            print(f"{mo} 的元数据里没有匹配 {a.kw!r} 的标题")
        return

    if a.cmd in ("index", "deepsearch"):
        mo = a.month
        cachef = os.path.join(CACHE, f"index_{mo}.json")
        if os.path.exists(cachef):
            res = json.load(open(cachef))
            print(f"# 用缓存 {cachef}（{len(res)} 条）", file=sys.stderr)
        else:
            mdir = month_dir(tree, mo)
            parts = tree[mdir]["parts"]
            out = []

            def scan_one(k):
                s = session()
                url = f"{BASE}/{mdir}/part{k}.tar"
                ms = members_of_part(s, url, parts[k])
                print(f"  part{k}: {len(ms)} 个文件", file=sys.stderr)
                return [{"part": k, "name": os.path.basename(n), "offset": o, "size": sz}
                        for n, o, sz, _ in ms]

            with ThreadPoolExecutor(getattr(a, "jobs", 8)) as ex:
                for chunk in ex.map(scan_one, sorted(parts)):
                    out += chunk
            res = out
            json.dump(res, open(cachef, "w"), ensure_ascii=False, indent=1)
            print(f"写入 {cachef}，共 {len(res)} 条", file=sys.stderr)
        if a.cmd == "deepsearch":
            kw = a.kw.lower()
            n = 0
            for x in res:
                if kw in x["name"].lower():
                    print(f"part{x['part']}  {x['size'] / 1e6:8.1f} MB  {x['name']}")
                    n += 1
            print(f"# 共 {n} 条", file=sys.stderr)
        return

    res = locate(a.name, a.month, tree=tree, exact=getattr(a, "exact", False))
    if a.cmd == "find":
        for mo, k, name, doff, size, total, url in res:
            print(json.dumps({"month": mo, "part": k, "name": name, "offset": doff,
                              "size": size, "part_size": total, "url": url},
                             ensure_ascii=False, indent=2))
        return
    if len(res) > 1 and not a.all:
        print("同名文件出现在多个位置，未下载（避免混进错误样本）：")
        for mo, k, name, doff, size, total, url in res:
            print(f"   {mo} part{k}  {size / 1e6:.1f} MB  {url}")
        raise SystemExit("请加 --month 指定月份，或加 --all 全部下载")
    for mo, k, name, doff, size, total, url in res:
        download(url, doff, size, os.path.join(a.out, name))


if __name__ == "__main__":
    main()
