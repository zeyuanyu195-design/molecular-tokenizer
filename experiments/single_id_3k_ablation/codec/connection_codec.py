"""Infer the endpoint atoms and earlier fragment using only a flat fragment sequence."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stereo_codec import resolve
from network_codec import NetworkRules, assemble_network, build_network, candidate_bin


def shape(graph):
    elements = graph["z"]
    if len(elements) == 1:
        return {6:"C", 7:"N", 8:"O", 9:"halogen", 17:"halogen", 35:"halogen",
                53:"halogen"}.get(elements[0], "other_atom")
    cyclic = len(graph["edges"]) >= len(elements)
    return ("ring" if cyclic else "acyclic") + ("_carbon" if all(z==6 for z in elements) else "_hetero")


class ConnectionRules(NetworkRules):
    def __init__(self, ids, book, trace=None):
        super().__init__(ids, book)
        self.trace = trace
        self.fields = set(book.get("infer_fields", ()))
        self.shapes = {}
        self.graphs = book["motifs"]
        self.incident = [[] for _ in ids]

    def shape_at(self, i):
        a = self.motifs[i]
        if a not in self.shapes:
            self.shapes[a] = shape(self.graphs[a]["graph"])
        return self.shapes[a]

    def rule(self, i, field, slot, ctx):
        rule = super().rule(i, field, slot, ctx)
        # Singleton words retain the earlier, shorter context schema.
        if rule is None and len(ctx) == 5:
            return super().rule(i, field, slot, ctx[:2 if field == "site" else 3])
        return rule

    def select(self, i, field, slot, options, actual=None):
        if field != "parent":
            return super().select(i, field, slot, options, actual)
        context = self.features.connection(field, i, options) + (
            self.shape_at(options[0]), self.shape_at(options[1]) if len(options)>1 else "none")
        distances = [i-j for j in options]
        if field in self.fields:
            distance = self.decide(i, field, slot, distances, context)
            parent = i-distance
            self.features.parent = parent
        else:
            parent = super().select(i, field, slot, options, actual)
        if self.trace:
            self.trace(i, field, slot, context, distances, i-parent)
        return parent

    def select_direction(self, i, slot, parent, kind):
        if self.trace or "site" in self.fields:
            self.incident[parent].append((kind, i, slot, False))
            self.incident[i].append((kind, parent, slot, True))
        return super().select_direction(i, slot, parent, kind)

    def select_site(self, i, slot, candidates, kind, prior, actual=None):
        if not self.trace and "site" not in self.fields:
            return super().select_site(i, slot, candidates, kind, prior, actual)
        links = self.incident[i]
        if slot == 0:
            # Same scarce-bond and partner order as the graph assembler.
            sites = self.graphs[self.motifs[i]]["sites"]
            links.sort(key=lambda row: (len(sites[row[0]-1]), -row[0], row[1], row[2]))
        bond, partner, _, is_earlier = links[slot]
        assert bond == kind and is_earlier == prior
        context = (str(kind), "earlier" if prior else "later", self.shape_at(partner),
                   candidate_bin(len(candidates)), candidate_bin(len(links)))
        if "site" in self.fields:
            value = self.decide(i, "site", slot, candidates, context)
        else:
            value = super().select_site(i, slot, candidates, kind, prior, actual)
        if self.trace:
            self.trace(i, "site", slot, context, candidates, value)
        return value


def network(ids, book, trace=None):
    rules = ConnectionRules(ids, book, trace)
    return build_network(rules.motifs, book["motifs"], rules)


def decode(ids, book):
    words = [book["entries"][k] for k in ids]
    edges = network(ids, book)
    return assemble_network(resolve(words, book, edges), book["motifs"], edges)


if __name__ == "__main__":
    print(decode(json.loads(sys.argv[2]), json.loads(Path(sys.argv[1]).read_bytes())))
