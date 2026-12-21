"""Replay a single token per fragment with shared, context-sensitive local site preferences."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from port_codec import Decisions, assemble_network, build_network


def choose(rule, candidates):
    if rule is None:
        return candidates[0]
    op, value = rule
    if op == "atom":
        return value if value in candidates else candidates[0]
    if op == "front":
        return candidates[value-1] if value <= len(candidates) else candidates[0]
    if op == "back":
        return candidates[-value] if value <= len(candidates) else candidates[0]
    raise ValueError(rule)


class SiteRules(Decisions):
    def __init__(self, words):
        super().__init__([{(f,s):v for f,s,v in w["overrides"]} for w in words], False)
        self.preferences = [{(j,k,d):(op,v) for j,k,d,op,v in w["site_rules"]} for w in words]

    def select_site(self, index, slot, candidates, kind, prior, actual=None):
        rules = self.preferences[index]
        direction = "earlier" if prior else "later"
        for k,d in [(kind,direction),(kind,"*"),(0,direction),(0,"*")]:
            if (slot,k,d) in rules:
                return choose(rules[slot,k,d],candidates)
        return candidates[0]


def decoded_network(ids, book):
    words = [book["entries"][k] for k in ids]
    return build_network([str(w["a"]) for w in words],book["motifs"],SiteRules(words))


def decode(ids, book):
    words = [book["entries"][k] for k in ids]
    return assemble_network(words, book["motifs"], decoded_network(ids,book))


if __name__=="__main__":
    print(decode(json.loads(sys.argv[2]),json.loads(Path(sys.argv[1]).read_bytes())))
