"""Read a flat fragment ID sequence using rules evaluated only on the decoder state."""
import json
import sys
from pathlib import Path
from functools import lru_cache
from itertools import combinations

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cluster_codec import choose
from port_codec import assemble_network, build_network


def element_class(graph):
    z = graph["z"]
    if len(z)>1:
        return "multi"
    return {6:"C",7:"N",8:"O",9:"halogen",17:"halogen",35:"halogen",53:"halogen"}.get(z[0],"other_atom")


def candidate_bin(n):
    return str(n) if n<=2 else "3+"


class Features:
    def __init__(self, seq, atom_classes):
        self.seq = seq
        self.classes = atom_classes
        self.parent = None

    def connection(self, field, i, options, kind=0):
        if field in ("count","parent"):
            role = "first" if i==0 else "last" if i==len(self.seq)-1 else "interior"
            partner = self.classes[self.seq[i-1]] if i else "none"
            return (role,partner,candidate_bin(len(options)))
        j = self.parent
        distance = "adjacent" if i-j==1 else "distant"
        return (distance,self.classes[self.seq[j]],str(kind) if field=="dir" else candidate_bin(len(options)))


@lru_cache(maxsize=2048)
def patterns(context):
    # More-specific rules take precedence. Each slot uses one feature subset.
    n=len(context)
    return tuple(tuple(v if j in positions else "*" for j,v in enumerate(context))
                 for size in reversed(range(n+1)) for positions in combinations(range(n),size))


class NetworkRules:
    def __init__(self, ids, book):
        words=[book["entries"][k] for k in ids]
        self.motifs=[str(w["a"]) for w in words]
        self.features=Features(self.motifs,book["atom_classes"])
        self.mode=book["context"]
        self.rules=[{(field,slot,tuple(ctx)):(op,v) for field,slot,ctx,op,v in w["rules"]} for w in words]

    def rule(self,i,field,slot,ctx):
        for pattern in patterns(ctx):
            rule=self.rules[i].get((field,slot,pattern))
            if rule:
                return rule
        return None

    def decide(self,i,field,slot,options,ctx):
        rule=self.rule(i,field,slot,ctx)
        if rule and rule[0] in ("value","distance"):
            rule=("atom",rule[1])
        return choose(rule, options)

    def select(self,i,field,slot,options,actual=None):
        ctx=self.features.connection(field,i,options) if self.mode=="contextual" else ()
        if field=="parent":
            distance=self.decide(i,field,slot,[i-j for j in options],ctx)
            self.features.parent=i-distance
            return i-distance
        return self.decide(i,field,slot,options,ctx)

    def select_direction(self,i,slot,parent,kind):
        ctx=self.features.connection("dir",i,(0,1,2),kind) if self.mode=="contextual" else ()
        return self.decide(i,"dir",slot,(0,1,2),ctx)

    def select_site(self,i,slot,candidates,kind,prior,actual=None):
        return self.decide(i,"site",slot,candidates,(str(kind),"earlier" if prior else "later"))


def network(ids,book):
    choices=NetworkRules(ids,book)
    return build_network(choices.motifs,book["motifs"],choices)


def decode(ids,book):
    words=[book["entries"][k] for k in ids]
    return assemble_network(words,book["motifs"],network(ids,book))


if __name__=="__main__":
    print(decode(json.loads(sys.argv[2]),json.loads(Path(sys.argv[1]).read_bytes())))
