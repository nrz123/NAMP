"""只在当前物理轨迹内共享格点价值。不同划分只交换前向提示，不复制证据。"""

from itertools import product
from math import prod

from . import uncertainty


def next_offset(offset, old, new):
    """逐级半格向上舍入等价于 floor((细坐标 + offset) / 格宽)。"""
    return tuple(
        int(b) + ((1 << (int(y) - 1)) if y > x else 0)
        for b, x, y in zip(offset, old, new, strict=True)
    )


def geometry(graph):
    return tuple(1 << int(x) for x in graph.exp), graph.offset


def overlaps(target, point, source, table):
    """用半开整数区间精确计算相交细格数，支持负坐标和不嵌套的粗格。"""
    widths, offsets = source
    bounds = []
    axes = []
    for k, w, b, s, o in zip(point, *target, widths, offsets, strict=True):
        lo = k * w - b + o
        hi = lo + w
        bounds.append((lo, hi, s))
        axes.append(range(lo // s, (hi - 1) // s + 1))
    # 高维时直接遍历已有稀疏记录，避免展开整个笛卡尔积。
    keys = product(*axes) if prod(map(len, axes)) <= len(table) else table
    for key in keys:
        if key not in table:
            continue
        size = 1
        for j, (lo, hi, s) in zip(key, bounds):
            length = min(hi, (j + 1) * s) - max(lo, j * s)
            if length <= 0:
                break
            size *= length
        else:
            yield key, size


class MultiscaleMemory:
    """Planner.value_cache 保留完整回传结果。local 只从本尺度的独立备份更新，跨层提示不进入它。"""

    def __init__(self):
        self.local = {}
        self.evidence = {}
        # 两套方差表和各自的均值表使用相同键。本层独立回传不能读入完整表的父层信息。
        self.local_variance = {}
        self.full_variance = {}
        self.noise = None
        self.begin()

    def begin(self):
        # 建图期间不写历史，补点重建和插值可以安全复用同一投影结果。
        self.memo = {}
        self.mass = {}
        self.sources = sorted(self.local, key=lambda key: prod(key[0]))

    def project(self, target, point):
        volume = prod(target[0])
        for source in self.sources:
            if source == target:
                continue
            table = self.local[source]
            total = weighted = covered = 0
            for key, area in overlaps(target, point, source, table):
                n = self.evidence[source].get(key, 0)
                if not n:
                    continue
                weight = area * n / (n + 1)
                if self.noise is not None:
                    weight /= self.noise + self.local_variance[source].get(key, self.noise)
                if max(source[0]) == 1:
                    weight *= self.mass.get(key, 0) + 1e-6
                total += weight
                covered += area
                weighted += weight * table[key]
            # 首选最细的可用分区，禁用覆盖不足的重映射。禁止跨分区叠加重复面积。
            if total and (max(source[0]) == 1 or 2 * covered >= volume):
                return weighted / total, source
        return None

    def attach(self, planner, graph):
        grid = geometry(graph)
        graph.cache_key = grid
        if hasattr(getattr(planner, "c", None), "risk_weight"):
            self.noise = planner.c.unknown_std**2
        graph.store = planner.value_cache.get(grid, {})
        for i, k in enumerate(graph.points):
            if k in graph.store or graph.dead(i):
                continue
            addr = (grid, k)
            if addr not in self.memo:
                self.memo[addr] = self.project(grid, k)
            item = self.memo[addr]
            if item is not None:
                graph.hints[i] = item[0]
                graph.hint_sources[i] = item[1]

    def prepare(self, planner, graph, chain, counts):
        """冻结选行后，独立备份不读提示及历史混合值。正常回传从同一份旧本层表起算。"""
        grid = graph.cache_key
        metrics = planner.metrics
        metrics["exact_reuses"] += sum(k in graph.store for k in graph.points)
        for source in graph.hint_sources.values():
            metrics["fine_hints" if max(source[0]) == 1 else "overlap_hints"] += 1
        graph.hints.clear()
        previous = self.local.get(grid, {})
        graph.store = previous.copy()
        local_values = graph.values()
        if self.noise is not None:
            old_variance = self.local_variance.get(grid, {})
            graph.variance = old_variance.copy()
        evidence = self.evidence.setdefault(grid, {})
        backed = set()
        for layer in reversed(chain["paths"]):
            for i in layer:
                k = graph.points[i]
                backed.add(k)
                if self.noise is not None:
                    a = uncertainty.backup(graph, i, planner.c, planner.layer_decay, local=True)
                else:
                    a, v = graph.best_action(i, local_values)
                row = graph.rows[i][a]
                if row.inferred:
                    # 插值可供当前决策使用，但不能作为下一次跨尺度投影的独立来源。
                    evidence.pop(k, None)
                    continue
                if self.noise is None:
                    local_values[i] = graph.assign(i, v, planner.c.value_fusion_p)
                # 同一组样本反复建图只算一份证据。显式零留在原尺度，不外推死点。
                n = row.samples if self.noise is not None else 1
                evidence[k] = 0 if graph.dead(i) else n + counts[k]
        if self.noise is not None:
            self.local_variance[grid] = graph.variance
            graph.variance = old_variance.copy()
        self.local[grid] = graph.store
        graph.store = previous.copy()
        return backed

    def commit(self, planner, graph, backed):
        # 只接收本轮实际按本层行为更新过的点。单纯父层赋值不等于根动作已覆盖。
        table = planner.value_cache.setdefault(graph.cache_key, {})
        for k in backed:
            table[k] = graph.store[k]
        if self.noise is not None:
            variance = self.full_variance.setdefault(graph.cache_key, {})
            for k in backed:
                variance[k] = graph.variance[k]
            graph.variance = variance
        graph.store = table
