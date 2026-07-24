import re, time
from dataclasses import dataclass

def wer(reference: str, hypothesis: str) -> float:
    r, h = reference.split(), hypothesis.split(); d=list(range(len(h)+1))
    for i, word in enumerate(r, 1):
        prev,d=d,[i]+[0]*len(h)
        for j, candidate in enumerate(h,1): d[j]=min(prev[j]+1,d[j-1]+1,prev[j-1]+(word!=candidate))
    return d[-1]/max(1,len(r))

def cer(reference: str, hypothesis: str) -> float:
    """Character error rate using Levenshtein edit distance."""
    previous = list(range(len(hypothesis) + 1))
    for i, char in enumerate(reference, 1):
        old, previous = previous, [i] + [0] * len(hypothesis)
        for j, candidate in enumerate(hypothesis, 1):
            previous[j] = min(old[j] + 1, previous[j - 1] + 1, old[j - 1] + (char != candidate))
    return previous[-1] / max(1, len(reference))

def numeric_accuracy(reference: str, hypothesis: str) -> float:
    a=set(re.findall(r"\d+(?:\.\d+)?",reference)); b=set(re.findall(r"\d+(?:\.\d+)?",hypothesis))
    return len(a&b)/max(1,len(a))
