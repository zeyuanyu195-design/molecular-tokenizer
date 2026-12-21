"""Reconstruct one molecule from a shared optional-port dictionary and flat integers."""
from collections import Counter, defaultdict
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fragment_codec import bits, reconstruct


class Decisions:
    """The same predictor runs on both sides. Only disagreements are serialized."""
    def __init__(self, patches, training):
        self.training = training
        self.patches = patches
        self.stats = Counter()
        self.missed = defaultdict(set)

    def select(self, index, field, slot, options, actual=None):
        if not options:
            raise ValueError("Empty candidate list")
        key = (field, slot)
        self.stats[field, "total"] += 1
        if len(options) == 1:
            self.stats[field, "one"] += 1
        if self.training:
            selected = options.index(actual)
            if selected:
                self.patches[index][key] = selected
                self.stats[field, "override"] += 1
                self.missed[field].add(index)
        else:
            selected = self.patches[index].get(key, 0)
        return options[selected]

    def select_site(self, index, slot, candidates, kind, prior, actual=None):
        return self.select(index, "site", slot, candidates, actual)

    def select_direction(self, index, slot, parent, kind):
        return self.patches[index].get(("dir", slot), 0)


def build_network(motifs, rules, decision, truth=None):
    """Each edge is [earlier fragment, later fragment, order, earlier site, later site, direction]."""
    used_degree = [0] * len(motifs)
    edges = []
    incident = [[] for _ in motifs]
    for i, a in enumerate(motifs):
        counts = rules[a]["degree"]
        # A new fragment usually connects once to the preceding prefix.
        upper = min(counts, sum(rules[motifs[j]]["degree"] - used_degree[j] for j in range(i)))
        options = list(range(upper+1))
        if upper:
            options[0], options[1] = 1, 0
        observed = truth[i] if truth is not None else None
        n = decision.select(i, "count", 0, options, len(observed) if observed is not None else None)
        for j in range(n):
            edge = observed[j] if observed is not None else None
            parents = [k for k in reversed(range(i)) if used_degree[k] < rules[motifs[k]]["degree"]]
            parent = decision.select(i, "parent", j, parents, edge[0] if edge else None)
            # Both motifs must admit at least one site for this bond order.
            kinds = [k for k in (1, 2, 3) if rules[a]["sites"][k-1] and rules[motifs[parent]]["sites"][k-1]]
            kind = decision.select(i, "bond", j, kinds, edge[2] if edge else None)
            used_degree[i] += 1
            used_degree[parent] += 1
            direction = decision.select_direction(i, j, parent, kind)
            if edge and edge[5]:
                direction = decision.patches[i]["dir", j] = edge[5]
            new = [parent, i, kind, None, None, direction]
            edges.append(new)
            incident[parent].append((new, 3, j, edge))
            incident[i].append((new, 4, j, edge))
    for i, (a, links) in enumerate(zip(motifs, incident, strict=True)):
        rule = rules[a]
        loads = Counter()
        # Scarce bond types get first choice; sequence order breaks ties.
        links.sort(key=lambda item: (len(rule["sites"][item[0][2]-1]), -item[0][2],
                                     item[0][1] if item[1]==3 else item[0][0], item[2]))
        for j, (edge, end, _, original) in enumerate(links):
            kind = edge[2]
            group, other_end = (0, 4) if end == 4 else (1, 3)
            neighbor = edge[group]
            excluded = {other[end] for other, side, _, _ in links
                        if side == end and other[group] == neighbor and other[other_end] is not None
                        and other[other_end] == edge[other_end] and other[end] is not None}
            candidates = [atom for atom in rule["sites"][kind-1]
                          if atom not in excluded and loads[atom] + kind <= rule["capacity"][str(atom)]]
            edge[end] = decision.select_site(i, j, candidates, kind, end == 4, original[end] if original else None)
            loads[edge[end]] += kind
    return edges


def decode(ids, book):
    words = [book["entries"][k] for k in ids]
    return decode_words(words, book["motifs"])


def decode_words(words, rules):
    motifs = [str(w["a"]) for w in words]
    patches = [{(field,j):v for field,j,v in w["overrides"]} for w in words]
    edges = build_network(motifs, rules, Decisions(patches, False))
    return assemble_network(words, rules, edges)


def assemble_network(words, rules, edges, *, return_mol=False):
    motifs = [str(w["a"]) for w in words]
    incident = [[] for _ in words]
    for index, (early, late, kind, start, end, direction) in enumerate(edges):
        incident[early].append((False, index, start, 0, 0, late, end))
        incident[late].append((True, index, end, kind, direction, early, start))
    queue, graphs, payloads = [], {}, []
    for i, w in enumerate(words):
        g = dict(rules[motifs[i]]["graph"])
        for field, local, value in w["chemistry"]:
            g[field] = list(g[field])
            g[field][local] = value
        events, directions = [], []
        # Keep the established fixed-graph codec's bond insertion convention,
        # including tie breaks for parallel links between a pair of motifs.
        for close, edge, atom, kind, direction, _, _ in sorted(incident[i], key=lambda x: (not x[0], x[2], x[5], x[6])):
            if close:
                rank = queue.index(edge) + 1
                queue.pop(rank-1)
                if direction:
                    directions.append((len(events), direction))
            else:
                queue.append(edge)
                rank = 0
            events.append([atom, rank, kind])
        g.update(events=events, external=directions)
        graphs[str(i)] = g
        payloads.append(bits(g))
    assert not queue
    if return_mol:
        from graph_codec import decode as decode_graph
        return decode_graph(list(enumerate(payloads)), graphs, True, return_mol=True)
    return reconstruct(range(len(words)), graphs, payloads)


if __name__ == "__main__":
    dictionary = json.loads(Path(sys.argv[1]).read_bytes())
    print(decode(json.loads(sys.argv[2]), dictionary))
