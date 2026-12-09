#!/usr/bin/env python3
"""Exact finite checks for Quantitative correspondence coloring. Python 3.8+.

Run directly with python3. No network, third-party modules or floating-point
decisions. Large-board checks use rational envelopes valid on whole intervals.
"""
import json
import os
os.environ["OMP_NUM_THREADS"] = "1"

from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, product
from math import comb, isqrt
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile


def multiply(values):
    result = 1
    for value in values:
        result *= value
    return result


def subsets(items):
    for n in range(len(items) + 1):
        yield from combinations(items, n)


def bit_count(mask):
    return bin(mask).count("1")


def ceil_root(n, k):
    if k == 2:
        return 0 if n == 0 else 1 + isqrt(n - 1)
    low, high = 0, 1 << ((n.bit_length() + k - 1) // k)
    while low < high:
        mid = (low + high) // 2
        if mid ** k >= n:
            high = mid
        else:
            low = mid + 1
    return low


class Board:
    """One entry per hyperedge, one partial matching per intersecting pair."""

    def __init__(self, edges, size, rule, cap=None, p=None):
        self.edges = tuple(tuple(e) for e in edges)
        self.L, self.k = size, len(self.edges[0])
        self.p = Q(1, 100 * self.k) if p is None else p
        self.a = self.p / size
        self.tokens = tuple(product(range(len(edges)), range(size)))
        self.blocks = {t: {} for t in self.tokens}
        self.endpoint = {}
        for e in self.edges:
            assert len(set(e)) == len(e) == self.k
        for i, j in combinations(range(len(edges)), 2):
            common = set(edges[i]).intersection(edges[j])
            assert len(common) <= 1
            if not common:
                continue
            self.endpoint[i, j] = self.endpoint[j, i] = common.pop()
            for x, y in rule(i, j, size):
                assert 0 <= x < size and 0 <= y < size
                assert j not in self.blocks[i, x] and i not in self.blocks[j, y]
                self.blocks[i, x][j] = y
                self.blocks[j, y][i] = x
        actual = max(len(g) for t in self.tokens for g in self.groups(t))
        self.T = actual if cap is None else cap
        assert actual <= self.T <= size
        self.d = self.p * (1 - self.a) ** (self.k * self.T)
        self.b = 1 - self.d * self.T / size
        self.veto = {t: (1 - self.a) ** (self.k * self.T - len(neighbors))
                     for t, neighbors in self.blocks.items()}
        self.joint = lru_cache(None)(self._joint)
        self.avoid = lru_cache(None)(self._avoid)
        self.charge = lru_cache(None)(self._charge)

    def groups(self, token):
        e = token[0]
        return tuple(tuple((g, z) for g, z in self.blocks[token].items()
                           if self.endpoint[e, g] == v) for v in self.edges[e])

    def _joint(self, chosen):
        fixed = dict(chosen)
        if len(fixed) != len(chosen):
            return Q(0)
        forbidden = {}
        for token in chosen:
            for edge, x in self.blocks[token].items():
                if edge in fixed:
                    if fixed[edge] == x:
                        return Q(0)
                else:
                    forbidden.setdefault(edge, set()).add(x)
        return (self.a ** len(chosen) * multiply(self.veto[t] for t in chosen)
                * multiply(1 - self.a * len(u) for u in forbidden.values()))

    def _avoid(self, targets):
        return sum((-1) ** len(s) * self.joint(tuple(sorted(s))) for s in subsets(targets))

    def _charge(self, t, u):
        e, f = t[0], u[0]
        assert e != f
        left, right = self.blocks[t], self.blocks[u]
        common = left.keys() & right.keys()
        return (int(left.get(f) == u[1]) + 2 * self.a * ((e, f) in self.endpoint)
                + self.a * sum(left[g] == right[g] for g in common)
                + self.a ** 2 * len(common))

    def ghost_pass(self, group):
        return self.b / self.avoid(group)


def identity(i, j, size):
    return tuple((x, x) for x in range(size))


def twist(i, j, size):
    return tuple((x, (x + int((i, j) == (0, 1))) % size) for x in range(size))


def partial(i, j, size):
    return tuple((x, (x + i * j + j + 1) % size) for x in range(size)
                 if (2 * i + j + x) % 4)


def permuted_rule(seed, partial_matching=False):
    """Reproduce the fixed permutations of the earlier probe in pair order."""
    rng = Random(seed)

    def matching(i, j, size):
        targets = list(range(size))
        rng.shuffle(targets)
        return tuple((x, y) for x, y in enumerate(targets)
                     if not partial_matching or rng.randrange(4) != 0)
    return matching


def shared(i, j, size):
    def image(x):
        if i == 0 and j % 2 and x < 2:
            return 1 - x
        return x
    return tuple((x, image(x)) for x in range(size))


def book_board(size, p=None):
    edges = [(0, 1)] + [(end, page + 2) for page in range(size) for end in (0, 1)]

    def matching(i, j, length):
        return [(0, 0)] if i == 0 or (i - 1) // 2 == (j - 1) // 2 else []
    return Board(edges, size, matching, size, p)


def fano_edges():
    return [tuple((i + j) % 7 for j in (0, 1, 3)) for i in range(7)]


def literal_probabilities(board, token):
    """Independently enumerate all raw states; integrate each eligible veto once.

    Histograms group states of equal probability with the same eligible tokens.
    The inner loop uses integer masks, including on the million-state K5.
    """
    b = board
    edge_count = len(b.edges)
    groups = b.groups(token)
    central = tuple((token[0], x) for x in range(b.L))
    tests = tuple(t for g in groups + (central,) for t in g)
    bits = {t: 1 << (t[0] * b.L + t[1]) for t in b.tokens}
    tests_bits = [(bits[t], sum(bits[h, x] for h, x in b.blocks[t].items()), 1 << i)
                  for i, t in enumerate(tests)]

    def half_histogram(indices):
        classes = Counter()
        for row in product(range(-1, b.L), repeat=len(indices)):
            mask = sum(bits[e, x] for e, x in zip(indices, row) if x >= 0)
            eligible, clear = 0, 0
            for own, conflicts, flag in tests_bits:
                if not mask & conflicts:
                    clear |= flag
                    if mask & own:
                        eligible |= flag
            classes[eligible, clear, row.count(-1)] += 1
        return classes

    left = half_histogram(range(edge_count // 2))
    right = half_histogram(range(edge_count // 2, edge_count))
    hist = Counter()
    for (left_eligible, left_clear, left_idle), nleft in left.items():
        for (right_eligible, right_clear, right_idle), nright in right.items():
            eligible = (left_eligible & right_clear) | (right_eligible & left_clear)
            hist[left_idle + right_idle, eligible] += nleft * nright
    assert sum(hist.values()) == (b.L + 1) ** edge_count
    masses = [(1 - b.p) ** j * b.a ** (edge_count - j) for j in range(edge_count + 1)]
    by_mask = Counter()
    for (idle, mask), count in hist.items():
        by_mask[mask] += count * masses[idle]
    assert sum(by_mask.values()) == 1
    layouts = [groups] + [groups[:j] + groups[j + 1:] + (central,) for j in range(b.k)]
    answer = []
    for layout in layouts:
        tested = {t for g in layout for t in g}
        relevant = [(1 << i, 1 - b.veto[t]) for i, t in enumerate(tests) if t in tested]
        answer.append(sum(mass * multiply(v for bit, v in relevant if mask & bit)
                          for mask, mass in by_mask.items()))
    return answer


def audit_layout(b, groups, central, termwise):
    budget = Q(0)
    costs = {}
    for left, right in combinations(range(len(groups)), 2):
        total = Q(0)
        for t, u in product(groups[left], groups[right]):
            value = b.charge(t, u)
            costs[t, u] = costs[u, t] = value
            total += value
        if central and right == len(groups) - 1:
            for outer in groups[left]:
                assert sum(b.charge(outer, x) for x in groups[right]) <= 2
        else:
            adjacent = sum((t[0], u[0]) in b.endpoint
                           for t, u in product(groups[left], groups[right]))
            assert adjacent <= b.k * b.L
            assert total <= 2 * b.k * b.L + b.L ** 2 * b.k ** 2 * (b.a + b.a ** 2)
        budget += total
    if termwise:
        options = [tuple(subsets(g)) for g in groups]
        for selection in product(*options):
            chosen = tuple(t for part in selection for t in part)
            joint = b.joint(tuple(sorted(chosen)))
            separated = multiply(b.joint(tuple(sorted(part))) for part in selection)
            if len(dict(chosen)) < len(chosen):
                assert joint == separated == 0
            else:
                charge = sum(costs.get(pair, 0) for pair in combinations(chosen, 2))
                assert abs(joint - separated) <= b.a ** len(chosen) * charge
    raw = b.avoid(tuple(t for g in groups for t in g))
    product_raw = multiply(b.avoid(g) for g in groups)
    assert abs(raw - product_raw) <= 2 * b.a ** 2 * budget <= 16 * b.k ** 4 * b.p ** 2 / b.L
    return raw


def check_board(name, b):
    reference = literal_probabilities(b, (0, 0))
    cases = 0
    for token in b.tokens:
        assert b.joint((token,)) == b.d / b.L
        endpoint = b.groups(token)
        central = tuple((token[0], x) for x in range(b.L))
        for group in endpoint:
            covariance = b.avoid(group + central) - (1 - b.d) * b.avoid(group)
            assert abs(covariance) <= 16 * b.k ** 4 * b.p ** 2 / b.L
        for omit in [None] + list(range(b.k)):
            far = tuple(g for j, g in enumerate(endpoint) if j != omit)
            layout = far if omit is None else far + (central,)
            raw = audit_layout(b, layout, omit is not None, token == (0, 0))
            passes = [b.ghost_pass(g) for g in far]
            assert all(b.b <= v <= 1 for v in passes)
            expected = b.b ** b.k if omit is None else (1 - b.d) * b.b ** (b.k - 1)
            assert abs(raw * multiply(passes) - expected) <= 16 * b.k ** 4 * b.p ** 2 / b.L
            if token == (0, 0):
                assert raw == reference[0 if omit is None else omit + 1]
            cases += 1
    print("  %-19s %4d root statistics, %d literal states" %
          (name, cases, (b.L + 1) ** len(b.edges)))
    return cases, (b.L + 1) ** len(b.edges)


def stress_covariances(name, original):
    # Deliberately outside the lemma's p range. These are empirical regression
    # inequalities on the ten fixed covers; the all-board argument uses small p.
    def same_matching(i, j, size):
        return [(x, original.blocks[i, x][j]) for x in range(size)
                if j in original.blocks[i, x]]
    b = Board(original.edges, original.L, same_matching, original.T, Q(1, 3))
    largest_blocker, largest_cov = -1, -1
    scale = b.d ** 2 / b.L
    for t in b.tokens:
        groups = b.groups(t)
        central = tuple((t[0], x) for x in range(b.L))
        passes = [b.ghost_pass(g) for g in groups]
        raw = b.avoid(tuple(x for group in groups for x in group))
        assert abs(raw * multiply(passes) - b.b ** b.k) <= 8 * scale
        for j, g in enumerate(groups):
            far = tuple(x for i, group in enumerate(groups) if i != j for x in group)
            defect = (b.avoid(far + central) * multiply(v for i, v in enumerate(passes) if i != j)
                      - (1 - b.d) * b.b ** (b.k - 1))
            covariance = b.avoid(g + central) - (1 - b.d) * b.avoid(g)
            assert max(abs(defect), abs(covariance)) <= 8 * scale
            largest_blocker = max(largest_blocker, defect)
            largest_cov = max(largest_cov, covariance)
    if name == "Fano partial":
        assert largest_blocker == Q(2121010990081648826866980875, 181941733757645274224928227328)
        assert largest_cov == Q(198936625, 58773123072)


def check_edge_factors():
    rows = 0
    for size, groups in ((3, 3), (2, 4)):
        palette = [set(s) for s in subsets(tuple(range(size)))]
        a = Q(1, 100 * groups * size)
        for family in product(palette, repeat=groups):
            joint = 1 - a * len(set().union(*family))
            separate = multiply(1 - a * len(u) for u in family)
            bound = sum(a * len(u & v) + a * a * len(u) * len(v)
                        for u, v in combinations(family, 2))
            assert a * sum(map(len, family)) <= Q(1, 100)
            assert 1 - size * a <= joint <= 1 and abs(joint - separate) <= bound
            rows += 1
    # A selected pair can have both a direct conflict and a common identical blocker.
    triangle = Board([(0, 1), (0, 2), (0, 3)], 2, identity)
    t, u = (0, 0), (1, 0)
    assert triangle.blocks[t][1] == 0 and triangle.blocks[t][2] == triangle.blocks[u][2]
    assert triangle.charge(t, u) == 1 + 3 * triangle.a + triangle.a ** 2
    # Vertex 0 supports one endpoint group of four selected candidates.
    # Their forbidden tokens on the unselected edge numbered 1 are all different.
    size = 4
    def disjoint_forbiddances(i, j, size):
        if j >= 2 and i < 2:
            return [(0 if i == 0 else j - 2, 0)]
        return []
    star = Board([(0, i + 1) for i in range(size + 2)], size, disjoint_forbiddances)
    selected = star.groups((0, 0))[0]
    assert len(selected) == star.T == size
    assert {star.blocks[t][1] for t in selected} == set(range(size))
    return rows


class Statistic:
    """Raw occurrences, success decisions and private ghosts for one root."""

    def __init__(self, board, root, near=None):
        self.b = board
        self.n = len(board.edges)
        self.units = []
        self.ghosts = []
        if near is None:
            targets = [((root[0], x), None) for x in range(board.L)]
        else:
            targets = [(t, near) for t in board.groups(root)[board.edges[root[0]].index(near)]]
        for token, omitted in targets:
            own, _ = token
            candidates = [] if omitted is None else [(own, x) for x in range(board.L)]
            ghost_ids = []
            for v, group in zip(board.edges[own], board.groups(token)):
                if v == omitted:
                    continue
                candidates.extend(group)
                ghost_ids.append(self.n + len(self.ghosts))
                self.ghosts.append(board.ghost_pass(group))
            assert len(candidates) == len(set(candidates))
            self.units.append((tuple(candidates), tuple(ghost_ids)))
        self.width = 2 * board.L + 1

    def domains(self):
        # A compressed edge coordinate consists of idle, or (proposal, veto outcome).
        b = self.b
        result = []
        for e in range(self.n):
            choices = [0]
            for x in range(b.L):
                if b.veto[e, x] > 0:
                    choices.append(1 + 2 * x)
                if b.veto[e, x] < 1:
                    choices.append(2 + 2 * x)
            result.append(choices)
        return result + [([0, 1] if g < 1 else [0]) for g in self.ghosts]

    def truth(self, row):
        # Compute the tested variable directly, with no failure witnesses.
        proposals = {(e, (v - 1) // 2) for e, v in enumerate(row[:self.n]) if v}
        kept = {t for t in proposals if row[t[0]] % 2 and
                not (proposals & set(self.b.blocks[t].items()))}
        raw, successes, counts = 0, 0, []
        for candidates, ghosts in self.units:
            fired = sum(row[g] for g in ghosts)
            count = len(proposals.intersection(candidates)) + fired
            has_success = bool(fired or kept.intersection(candidates))
            counts.append((count, has_success))
            raw += count
            successes += has_success
        return raw, raw - successes, tuple(counts)

    def certificate(self, row):
        bits = [1 << (self.width * i + v) for i, v in enumerate(row)]
        failure = {}
        degrees = []
        for e, value in enumerate(row[:self.n]):
            if value:
                t = e, (value - 1) // 2
                conflicts = [f for f, y in self.b.blocks[t].items()
                             if row[f] and (row[f] - 1) // 2 == y]
                degrees.append(len(conflicts))
                failure[t] = e if value % 2 == 0 else next(iter(conflicts), None)
        evidence, raw_bits = [], []
        owners, witnesses = Counter(), Counter()
        for candidates, ghosts in self.units:
            occurrences = [(t[0], failure[t]) for t in candidates if t in failure]
            occurrences += [(g, None) for g in ghosts if row[g]]
            all_failed = all(w is not None for _, w in occurrences)
            for owner, witness in occurrences:
                owners[owner] += 1
                raw_bits.append(bits[owner])
                item = bits[owner]
                if all_failed and witness is not None and witness != owner:
                    item |= bits[witness]
                    witnesses[witness] += 1
                evidence.append(item)
        record = raw_record = 0
        for bit in raw_bits:
            raw_record |= bit
        for item in evidence:
            record |= item
        R, X, counts = self.truth(row)
        m = self.b.k + 1
        J = max(degrees, default=0)
        assert R == len(evidence) and 0 <= X <= R <= (2 * self.b.k + 1) * self.b.L ** 2
        assert max(owners.values(), default=0) <= m
        assert max(witnesses.values(), default=0) <= m * J
        assert bit_count(record) <= 2 * R <= 16 * m * self.b.L
        return (sum(bits), R, X, counts, raw_record, record, evidence, m * (J + 1),
                max(owners.values(), default=0), max(witnesses.values(), default=0))


def check_perturbations(stat, rows):
    prepared = [stat.certificate(row) for row in rows]
    flags = Counter()
    m = stat.b.k + 1
    J = 100 * (2 * stat.b.L - 1).bit_length()
    for _, old_r, old_x, old_units, raw_record, record, evidence, local_c, own, wit in prepared:
        assert local_c <= m * (J + 1)
        flags["multiple units per proposal"] += own > 1
        flags["shared witness"] += wit > 1
        for new_bits, new_r, new_x, new_units, _, _, _, new_c, _, _ in prepared:
            raw_changes = bit_count(raw_record & ~new_bits)
            j = bit_count(record & ~new_bits)
            spoiled = sum((new_bits & item) != item for item in evidence)
            assert new_r >= old_r - m * raw_changes
            assert new_x >= old_x - spoiled
            assert spoiled <= j * local_c <= j * m * (J + 1)
            flags["pairs"] += 1
            if local_c <= 2 * m and new_c > 2 * m:
                flags["cross lower exception threshold"] += 1
            if not raw_changes and new_x < old_x:
                flags["witness essential"] += 1
            if not j:
                for (n, had), (n2, has) in zip(old_units, new_units):
                    if n and not had and has and n2 > n:
                        flags["new success keeping all failures"] += 1
                    if had and not has and n2 >= n:
                        flags["lost success retaining raw"] += 1
    return flags


def exact_statistic_means(stat, rows, root, near):
    b = stat.b
    total = ER = EX = EY = Q(0)
    for row in rows:
        mass = Q(1)
        for e, code in enumerate(row[:stat.n]):
            if code:
                veto = b.veto[e, (code - 1) // 2]
                mass *= b.a * (veto if code % 2 else 1 - veto)
            else:
                mass *= 1 - b.p
        for fired, chance_pass in zip(row[stat.n:], stat.ghosts):
            mass *= 1 - chance_pass if fired else chance_pass
        R, X, units = stat.truth(row)
        total += mass
        ER += mass * R
        EX += mass * X
        EY += mass * sum(has for count, has in units)
    assert total == 1 and ER - EX == EY
    raw_expected = sum(len(candidates) * b.a for candidates, ghosts in stat.units)
    assert ER == raw_expected + sum(1 - v for v in stat.ghosts) <= (2 * b.k + 1) * b.p * b.L
    if near is None:
        tokens = [(root[0], x) for x in range(b.L)]
    else:
        tokens = b.groups(root)[b.edges[root[0]].index(near)]
    expected_surviving = Q(0)
    for token in tokens:
        groups = [g for v, g in zip(b.edges[token[0]], b.groups(token)) if v != near]
        sources = tuple(t for g in groups for t in g)
        if near is not None:
            sources += tuple((token[0], x) for x in range(b.L))
        expected_surviving += b.avoid(sources) * multiply(b.ghost_pass(g) for g in groups)
    assert len(stat.units) - EY == expected_surviving


def audit_certificates():
    sparse = Board([(0, 1), (0, 2)], 2, lambda i, j, size: [(0, 0)], cap=2)
    dense = Board(fano_edges(), 3, identity, cap=3)
    flags = Counter()
    for near in (None, 0):
        stat = Statistic(sparse, (0, 0), near)
        rows = tuple(product(*stat.domains()))
        exact_statistic_means(stat, rows, (0, 0), near)
        flags.update(check_perturbations(stat, rows))
        stat = Statistic(dense, (0, 0), near)
        # All ordered pairs in this positive-probability subspace, including
        # simultaneous changes to every unrecorded edge and private ghost.
        rows = []
        for i, active in enumerate(product((0, 1), repeat=stat.n)):
            rows.append(active + tuple(0 for _ in stat.ghosts))
            varied = tuple((1 + (e + i) % 2) if x else 0 for e, x in enumerate(active))
            rows.append(varied + tuple(int((g + i) % 5 == 0) for g in range(len(stat.ghosts))))
        domains = stat.domains()
        assert all(all(v in d for v, d in zip(row, domains)) for row in rows)
        flags.update(check_perturbations(stat, sorted(set(rows))))
    for field in ("multiple units per proposal", "shared witness", "witness essential",
                  "new success keeping all failures", "lost success retaining raw",
                  "cross lower exception threshold"):
        assert flags[field] > 0, field
    return flags


def exceptional_destination():
    """One recorded change, J lost failures, and an actually exceptional new row.

    All edges share a geometric vertex and have a private second endpoint.
    Store only matched tokens. The remaining tokens have empty incidences.
    All ghost and veto coins pass in these two positive-probability outcomes.
    """
    L = T = D = 32768
    h = (2 * D - 1).bit_length()
    J = 100 * h
    assert L >= 1024 * h and T >= J + 1
    root, old_witness, new_witness = 0, 1, 2
    hits = [(3 + i, 0) for i in range(J)]
    leaves = [(3 + J + i, 0) for i in range(J + 1)]
    blocks = {}
    def match(t, u):
        blocks.setdefault(t, set()).add(u)
        blocks.setdefault(u, set()).add(t)
    for color, candidate in enumerate(hits):
        match((root, color), candidate)
        match((old_witness, 0), candidate)
    match((hits[0][0], 1), (new_witness, 1))
    for leaf in leaves:
        match((new_witness, 0), leaf)
    active = {}
    for (e, x), others in blocks.items():
        neighbors = {f for f, y in others}
        assert 0 <= x < L and len(others) == len(neighbors) <= T
        active.setdefault(e, set()).update(neighbors)
    ball = {root}
    for _ in range(3):
        ball |= set().union(*(active[e] for e in ball))
    assert ball == set(active)

    def evaluate(proposals):
        conflicts = {t: proposals & blocks[t] for t in proposals}
        raw = {color: proposals & blocks[root, color] for color in range(J)}
        R = sum(len(items) for items in raw.values())
        Y = sum(any(not conflicts[t] for t in items) for items in raw.values())
        return R, R - Y, max(map(len, conflicts.values())), conflicts, raw
    old = set(hits) | {(old_witness, 0)}
    new = set(hits) | set(leaves) | {(new_witness, 0)}
    R0, X0, conflicts0, reasons, occurrences = evaluate(old)
    R1, X1, conflicts1, _, _ = evaluate(new)
    assert R0 == R1 == J <= 8 * 3 * L
    assert conflicts0 == J and conflicts1 == J + 1
    record = set()
    for items in occurrences.values():
        for t in items:
            assert reasons[t] == {(old_witness, 0)}
            record.add(t)
            record.update(reasons[t])
    assert len(record - new) == 1 and X0 - X1 == J <= 3 * (J + 1)
    assert len(new - old) == J + 2
    return J


def book_formula(size, p):
    a = p / size
    d = p * (1 - a) ** (2 * size)
    z = d / (size * (1 - a))
    U = a + (1 - a) * (1 - z) ** size
    V = a + (1 - a) * (1 - 2 * z) ** size
    b = 1 - d
    defect = (b / U) ** 2 * (V - U ** 2)
    assert size * z <= p and 1 - p <= b / U <= 1
    assert (1 - 2 * z) ** (size - 1) - p >= 1 - 3 * p
    assert (1 - p) ** 2 * (1 - 3 * p) >= 1 - 5 * p >= Q(9, 10)
    assert defect <= -Q(9, 10) * d ** 2 / size
    if size <= 3:
        b = book_board(size, p)
        groups = b.groups((0, 0))
        assert all(b.avoid(g) == U for g in groups)
        assert b.avoid(groups[0] + groups[1]) == V


def check_fluctuations():
    for size in (2, 3, 8, 32):
        for p in (Q(1, 200), Q(1, 251), Q(1, 2048)):
            book_formula(size, p)
    for size in (2, 4, 128):
        b = Board([(0, 1)], size, identity, cap=size)
        theta = (1 - b.d) ** 2
        variance = size * theta * (1 - theta)
        lower = size * (1 - b.p) ** 2 * (1 - 2 * b.p) * b.p
        assert b.ghost_pass(()) == b.b and variance >= lower > 0
        if size <= 4:
            hist = Counter()
            for row in product((0, 1), repeat=2 * size):
                counts = sum(row[i] * row[i + 1] for i in range(0, 2 * size, 2))
                passes = sum(row)
                hist[counts] += b.b ** passes * (1 - b.b) ** (2 * size - passes)
            assert all(hist[n] == comb(size, n) * theta ** n * (1 - theta) ** (size - n)
                       for n in range(size + 1))
        else:
            assert variance >= 1
            fourth = 3 * variance ** 2 + variance * (1 - 6 * theta * (1 - theta))
            assert fourth <= variance + 3 * variance ** 2 <= 4 * variance ** 2
    assert (Q(1, 4) - Q(1, 8)) ** 2 == Q(1, 64)


def ceil_div(a, b):
    return -((-a) // b)


def bound_power(n, den, scale):
    """Outward integer bounds on scale*(1-1/den)^n for n/den <= 1/100."""
    assert den > 0 and 0 <= 100 * n <= den
    term_lo = term_hi = total_lo = total_hi = scale
    for r in range(1, n + 1):
        num, divisor = n - r + 1, r * den
        term_lo = term_lo * num // divisor
        term_hi = ceil_div(term_hi * num, divisor)
        if r % 2:
            total_lo -= term_hi
            total_hi -= term_lo
        else:
            total_lo += term_lo
            total_hi += term_hi
        if term_hi <= 1:
            # The alternating remainder is bounded by the last term.
            return total_lo - 1, total_hi + 1
    return total_lo, total_hi


def rounded_ideals(k, L, T):
    """Certify the exact floor and ceiling without writing a denominator of size L^T."""
    pden = 100 * k
    bits = L.bit_length() + 25
    while True:
        scale = 1 << bits
        lo, hi = bound_power(k * T, pden * L, scale)
        d_lo, d_hi = lo // pden, ceil_div(hi, pden)
        b_lo = scale - ceil_div(d_hi * T, L)
        b_hi = scale - (d_lo * T // L)
        lo_pow, hi_pow = b_lo ** (k - 1), b_hi ** (k - 1)
        shift = k * bits
        upper_numerator = L * hi_pow * b_hi
        Lmin = (L * lo_pow * b_lo) >> shift
        Lmax = upper_numerator >> shift
        Tmin = -((-T * (scale - d_hi) * lo_pow) >> shift)
        Tmax = -((-T * (scale - d_lo) * hi_pow) >> shift)
        if Lmin == Lmax and Tmin == Tmax:
            # L_+ <= Lmax <= L*(b_hi/scale)^k implies
            # L_+^alpha <= L^alpha*(b_hi/scale)^(k-1) without a kth power
            # of a denominator that is already a (k-1)st power.
            assert (Lmax << shift) <= upper_numerator
            return Lmin, Tmin, hi_pow, scale ** (k - 1)
        # On the admissible nonterminal trajectories T>0. Identical adjacent
        # bounds certify rounding. A finite precision cap makes an inconclusive
        # verifier fail visibly even in an exact-integer corner case.
        bits += 32
        assert bits < 4 * L.bit_length() + 256, "integer rounding unresolved"


def small_exact_steps(k):
    p = Q(1, 100 * k)
    for L in (5, 13, 32):
        for T in (1, L // 2, L):
            d = p * (1 - p / L) ** (k * T)
            b = 1 - d * T / L
            ideal_L, ideal_T = L * b ** k, T * (1 - d) * b ** (k - 1)
            assert (1 - k * p) * p <= d <= p and b ** k >= 1 - k * p
            assert ideal_L - ideal_T == (L - T) * b ** (k - 1)
            assert (ideal_L - ideal_T) ** k / ideal_L ** (k - 1) == Q((L - T) ** k, L ** (k - 1))
            lo, hi, _, _ = rounded_ideals(k, L, T)
            assert lo == ideal_L.__floor__() and hi == ideal_T.__ceil__()
            for extra in (0, 1, 3):
                Lp, Tp = lo - extra, hi + extra
                numerator = (L - T) * b ** (k - 1) - 2 * (extra + 1)
                assert Lp - Tp >= numerator and Lp <= ideal_L
                if numerator > 0:
                    assert Lp > 0 and (Lp - Tp) ** k * ideal_L ** (k - 1) >= numerator ** k * Lp ** (k - 1)


def uniform_constants(k):
    """Scalar endpoints used in the all-D estimates in the proof."""
    m, p = k + 1, Q(1, 100 * k)
    M, N = 10 ** 7 * m ** 4, 1 + 6400 * k ** 2
    assert 1 / (1 - k * p) < 2  # geometric upper bound on exp(kp)
    assert 1 + 2 * p + k * p * (1 + p) <= 2
    assert 2 * comb(k, 2) * (2 * k + k ** 2 * (p + p ** 2)) <= 16 * k ** 4
    assert (2 * k + 1) * p <= m and (2 * k + 1) <= 2 * m
    assert 80800 * m ** 2 + 16 * k ** 4 * p ** 2 < M
    assert Q(6, 1) / (1 - k * p) <= 8 and 1 - k * p - Q(1, 4) >= Q(1, 2)
    assert (1 - k * p) * p >= p / 2 and (N - 1) * p / (64 * k) == 1
    assert Q(11, 10) ** 3 < Q(3, 2) < 2
    t0 = 8
    while 2 ** t0 < 128 * M * N * (k * (t0 + 2)) ** 3:
        t0 += 1
    D0 = 1 << (k * t0)
    assert D0 >= 16 * m and 3 * (2 * k + 1) * (4 * k + 1) ** 6 < D0 ** 7
    assert 512 * 4 ** 2 * 2 == 16384 and Q(1, 2) ** 5 > Q(1, 8) ** 2
    C = max(16384 * M * N, 256 * k * 2 ** t0)
    # At the largest small D these imply the all-small-D branch.
    assert C ** k >= (256 * k) ** k * (D0 - 1)
    for D in (1, 2, D0 - 1):
        finish = 32 * k * D + 1
        assert 3 * (2 * k * finish * D + 1) < finish ** 2
        assert (8 * (finish - D)) ** k <= C ** k * D ** (k - 1)
    # Both sides of the dyadic jump and non-perfect kth powers exercise the
    # ceil(D^alpha) in (8). h/4 is a rational lower bound for log(2D).
    for D in (D0, D0 + 1, (D0 << k) - 1, D0 << k, (D0 << k) + 1):
        h = (2 * D - 1).bit_length()
        P = (h + 1) * N * 8 * M * h * ceil_root(h, 2)
        q = (D.bit_length() - 1) // k
        power = D ** (k - 1)
        rounded = ceil_root(power, k)
        gap = 8 * P * rounded
        assert (rounded - 1) ** k < power <= rounded ** k
        assert h + 1 <= k * (q + 2) and 16 * P <= 128 * M * N * (k * (q + 2)) ** 3 <= 2 ** q
        assert gap <= D and gap ** k >= (4 * P) ** k * (D + gap) ** (k - 1)
        assert 4 ** (5 * k) * gap ** (2 * k) <= C ** (2 * k) * power ** 2 * h ** (5 * k)
    assert 3 * (Q(1, 16) + Q(1, 4)) == Q(15, 16) < 1
    assert 8 * Q(3, 2) + 8 == 20 < Q(50, 2)
    for r in (Q(i, 32) for i in range(33)):
        assert 1 - r * (2 - r) == (1 - r) ** 2 >= 0
    return M, N, D0


def probability_budget(k, D, h, L):
    m = k + 1
    assert D >= 16 * m and 1024 * h <= L <= 2 * D and 2 * D <= 2 ** h
    assert (1 + 4 * k * D ** 2) ** 3 <= D ** 9
    assert Q(3, 100 * (100 * h)) <= Q(1, 4)
    # Test each exceptional-event bound with its worst exponents, for every L>=1024h.
    assert 2 * D ** 100 <= 1 << (6 * 1024 * h)
    assert 2 * D ** 109 <= 1 << (200 * h)
    assert ((2 * k + 1) * L ** 2) ** 2 <= D ** 6 <= D ** 100
    c, s = m * (100 * h + 1), 16 * m * L
    t_sq = 100 ** 2 * c ** 2 * s * h
    assert t_sq > 50 ** 2 * c ** 2 * s and t_sq == 625 * h * 16 * c ** 2 * s
    assert 8 * D ** 20 * (D ** 100 + (1 << (625 * h))) < (1 << (625 * h)) * D ** 100
    assert 3 * (1 + 2 * k * D) * (1 + 4 * k * D ** 2) ** 6 < D ** 20
    B = 10 ** 7 * m ** 4 * ceil_root(L, 2) * h * ceil_root(h, 2)
    margin = B - 16 * k ** 4 * Q(1, 100 * k) ** 2
    assert margin > 0 and margin ** 2 > 4 * t_sq


def trajectory(k):
    M, N, D = uniform_constants(k)
    small_exact_steps(k)
    h = (2 * D - 1).bit_length()
    H = h * ceil_root(h, 2)
    debit = 8 * M * H
    max_starts = (h + 1) * N
    P = max_starts * debit
    gap = 8 * P * ceil_root(D ** (k - 1), k)
    L0 = D + gap
    assert L0 <= 2 * D and gap ** k >= (4 * P) ** k * L0 ** (k - 1)
    protected = (2 * P) ** k
    assert protected >= 1024 * h and protected >= (12 * M * H) ** 2
    probability_budget(k, D, h, protected)
    probability_budget(k, D, h, L0)
    upper_den = ceil_root(L0 ** (k - 1), k) - 1  # strict lower bound for L0^alpha
    assert upper_den > 0
    initial_power = gap ** k
    denominator_power = upper_den ** k
    floor_multiplier = 2 ** k * L0 ** (k - 1)
    shell_counts = Counter()
    L, T, steps = L0, D, 0
    while L <= 32 * k * T:
        assert 0 < T <= L and L >= protected
        B = M * ceil_root(L, 2) * H
        floor_sqrt = isqrt(L)
        assert 4 * (B + 1) <= L
        assert 99 * (L - T) > 200 * (B + 1)
        shell = (L - 1).bit_length()
        shell_counts[shell] += 1
        assert 0 <= shell <= h and shell_counts[shell] <= N
        assert (1 << shell) < 2 * L <= 2 * (1 << shell)
        ideal_floor, ideal_ceil, bpow_upper, scale = rounded_ideals(k, L, T)
        Lp, Tp = ideal_floor - B, ideal_ceil + B
        assert 2 * Lp >= L and Lp * (N - 1) <= L * (N - 2)
        assert Lp > Tp > 0
        # Upper b^(k-1) and floor(sqrt L) <= L^alpha give a stronger debit test.
        assert ((L - T) * bpow_upper - (Lp - Tp) * scale
                <= debit * floor_sqrt * bpow_upper)
        assert Lp <= ideal_floor
        steps += 1
        assert steps <= max_starts
        assert gap > steps * debit * upper_den
        assert (Lp - Tp) ** k * denominator_power >= (gap - steps * debit * upper_den) ** k * Lp ** (k - 1)
        assert Lp * floor_multiplier >= initial_power
        L, T = Lp, Tp
    assert steps and L > 32 * k * T and 3 * (2 * k * L * T + 1) < L ** 2
    return steps, len(shell_counts)


def incidence_board():
    # A piece may contain both ends of a nonedge. Vertex 5 belongs only to an
    # edgeless piece. Every short incidence edge gets fresh vertices.
    pieces = [({0, 1, 2}, {(0, 1), (1, 2)}), ({0, 3}, {(0, 3)}),
              ({1, 3, 4}, {(1, 3), (3, 4)}), ({2, 4}, {(2, 4)}), ({5}, set())]
    graph = set().union(*(ee for _, ee in pieces))
    pad = len(pieces)
    incidence = []
    for x in range(6):
        edge = [i for i, (vv, _) in enumerate(pieces) if x in vv]
        missing = 3 - len(edge)
        incidence.append(tuple(edge + list(range(pad, pad + missing))))
        pad += missing
    b = Board(incidence, 2, lambda i, j, size: partial(i, j, size) if (i, j) in graph else [])
    for t in b.tokens:
        x, c = t
        for v, group in zip(incidence[x], b.groups(t)):
            expected = set()
            if v < len(pieces):
                for i, j in pieces[v][1]:
                    for left, right in partial(i, j, b.L):
                        if (i, left) == (x, c):
                            expected.add((j, right))
                        if (j, right) == (x, c):
                            expected.add((i, left))
            assert set(group) == expected
    for i, j in graph:
        assert sum(i in vv and j in vv for vv, _ in pieces) == 1
    return b


def audit_locality_and_trimming():
    # One dense geometric piece, with degree cap three on each individual
    # token. The active degree of the center is already greater than k*T.
    def distributed(i, j, size):
        return [((j - 1) // 3, 0)] if i == 0 else []
    crowded = Board([(0, i + 1) for i in range(13)], 4, distributed)
    neighbors = set().union(*(crowded.blocks[0, x].keys() for x in range(crowded.L)))
    assert crowded.T == 3 and crowded.k * crowded.T < len(neighbors) <= crowded.k * crowded.L * crowded.T
    b = Board([(i, i + 1) for i in range(4)], 2, lambda i, j, size: [(0, 0)], cap=2)
    stat = Statistic(b, (0, 0), near=1)
    ghosts = (0,) * len(stat.ghosts)
    assert stat.truth((0, 0, 1, 0) + ghosts)[2] == ((1, True),)
    assert stat.truth((0, 0, 1, 1) + ghosts)[2] == ((1, False),)
    # Exhaust all trimming subsets of these palettes on all 3^4 raw rows.
    # Before trimming, remove colors hit by actual kept neighbors. A private
    # ghost deletion is also a subset operation, already covered by the masks.
    for raw in product((-1, 0, 1), repeat=4):
        kept = {(i, x) for i, x in enumerate(raw) if x >= 0 and
                all(raw[j] != y for j, y in b.blocks[i, x].items())}
        live = {i for i in range(4) if not any(e == i for e, _ in kept)}
        available = {t for t in b.tokens if t[0] in live and not (kept & set(b.blocks[t].items()))}
        for left in subsets(tuple(sorted(available))):
            retained = set(left)
            for token in left:
                for group in b.groups(token):
                    assert len(retained.intersection(group)) <= len(available.intersection(group))
                    for f, z in retained.intersection(group):
                        near = b.endpoint[token[0], f]
                        far = [g for v, g in zip(b.edges[f], b.groups((f, z))) if v != near]
                        assert f in live and all(not kept.intersection(g) for g in far)


def path_covers():
    choices = [()] + [((x, y),) for x, y in product(range(2), repeat=2)]
    choices += [((0, 0), (1, 1)), ((0, 1), (1, 0))]
    total = 0
    for first, second in product(choices, repeat=2):
        b = Board([(0, 1), (1, 2), (2, 3)], 2,
                  lambda i, j, size: first if i == 0 else second, cap=2)
        for t in b.tokens:
            direct = literal_probabilities(b, t)
            g, h = b.groups(t)
            c = tuple((t[0], x) for x in range(b.L))
            for j, layout in enumerate(((g, h), (h, c), (g, c))):
                assert direct[j] == audit_layout(b, layout, j > 0, False)
                ghosts = [b.ghost_pass(far) for far in (layout if not j else layout[:-1])]
                ideal = b.b ** 2 if j == 0 else (1 - b.d) * b.b
                assert abs(direct[j] * multiply(ghosts) - ideal) <= 16 * b.k ** 4 * b.p ** 2 / b.L
                total += 1
    assert len(choices) == 7 and total == 49 * 6 * 3
    return total


def main():
    if not __debug__:
        raise SystemExit("Verification requires Python assertions. Remove the -O option.")
    complete4 = tuple(combinations(range(4), 2))
    complete5 = tuple(combinations(range(5), 2))
    bip = tuple(product(range(3), range(3, 6)))
    star = [(0, i) for i in range(1, 6)] + [(1, 6)]
    boards = [
        ("K4 twisted", Board(complete4, 2, twist)),
        ("K4 partial", Board(complete4, 2, permuted_rule(824, True))),
        ("K5 shared", Board(complete5, 3, shared)),
        ("K5 permuted", Board(complete5, 3, permuted_rule(826))),
        ("K3,3 identity", Board(bip, 2, identity)),
        ("K3,3 twisted", Board(bip, 2, twist)),
        ("K3,3 partial", Board(bip, 2, permuted_rule(829, True))),
        ("inconsistent star", Board(star, 4, shared)),
        ("Fano twisted", Board(fano_edges(), 2, twist)),
        ("Fano partial", Board(fano_edges(), 2, permuted_rule(832, True))),
        ("two-page book", book_board(2)),
        ("three-page book", book_board(3)),
        ("padded pieces", incidence_board()),
    ]
    totals = [check_board(name, b) for name, b in boards]
    for name, b in boards[:10]:
        stress_covariances(name, b)
    factors = check_edge_factors()
    more = path_covers()
    check_fluctuations()
    audit_locality_and_trimming()
    flags = audit_certificates()
    exceptional_drop = exceptional_destination()
    print("  %d root statistics on named boards; %d literal proposal states" %
          (sum(n for n, _ in totals), sum(n for _, n in totals)))
    print("  %d additional comparisons on all 49 two-matching path covers" % more)
    print("  %d forbidden-set systems; %d ordered certificate perturbations" % (factors, flags["pairs"]))
    print("  %d perturbations require a conflict witness; %d preserve old failures and add a success" %
          (flags["witness essential"], flags["new success keeping all failures"]))
    print("  exceptional destination: one recorded change loses %d certified failures" % exceptional_drop)
    total = 0
    trajectories = {}
    for k in (2, 3, 4, 5, 7):
        rounds, shells = trajectory(k)
        print("  k=%d: %d exact rounded rounds, %d occupied shells, atomic finish" % (k, rounds, shells))
        trajectories[str(k)] = {"transitions": rounds, "occupied_shells": shells}
        total += rounds
    summary = {
        "status": "pass",
        "boards": [
            {"name": name, "root_statistics": count, "literal_proposal_states": states}
            for (name, _), (count, states) in zip(boards, totals)
        ],
        "root_statistics": sum(count for count, _ in totals),
        "literal_proposal_states": sum(states for _, states in totals),
        "path_covers": 49,
        "path_comparisons": more,
        "forbidden_set_systems": factors,
        "ordered_certificate_perturbations": flags["pairs"],
        "perturbations_requiring_a_witness": flags["witness essential"],
        "perturbations_preserving_failures_and_adding_a_success": flags["new success keeping all failures"],
        "exceptional_destination_loss": exceptional_drop,
        "trajectories_by_rank": trajectories,
        "rounded_trajectory_transitions": total,
    }
    destination = Path(__file__).resolve().with_name("summary.json")
    with NamedTemporaryFile("w", dir=destination.parent, encoding="utf-8", delete=False) as output:
        try:
            json.dump(summary, output, sort_keys=True, indent=2)
            output.write("\n")
            output.close()
            os.replace(output.name, destination)
        finally:
            Path(output.name).unlink(missing_ok=True)
    print("PASS (%d certified trajectory transitions)" % total)


if __name__ == "__main__":
    main()
