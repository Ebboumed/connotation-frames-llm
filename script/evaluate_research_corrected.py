#!/usr/bin/env python3
"""Recompute lexical and contextual agreement from archived predictions.

Run from the GitHub repository root:
    python3 script/evaluate_research.py
Requires Python 3.9+ only. Never sends model requests.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

LABELS = {"Positive", "Neutral", "Negative"}
MODELS = ["gemma-4-31B-it", "glm-5.3-flash", "gpt-oss-120b", "qwen3.8-27b"]

def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def label(s):
    s = (s or "").strip()
    return s if s in LABELS else None

def kappa(pairs):
    if not pairs: return float("nan")
    n = len(pairs)
    agree = sum(a == b for a, b in pairs) / n
    a, b = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    expected = sum(a[k] * b[k] for k in LABELS) / (n * n)
    return (agree - expected) / (1 - expected) if expected < 1 else float("nan")

def report(name, pairs, invalid=0):
    correct = sum(a == b for a, b in pairs)
    print(f"{name}: {correct}/{len(pairs)} = {correct/len(pairs):.1%} "
          f"(kappa={kappa(pairs):.3f}; invalid/missing={invalid})" if pairs else
          f"{name}: no valid comparisons")
    for gold in ("Negative", "Neutral", "Positive"):
        subset = [b for a, b in pairs if a == gold]
        if subset:
            print(f"  {gold} recall: {sum(x == gold for x in subset)}/{len(subset)}")

def last_attempt(rows, key_cols):
    # Preserve the final recorded attempt for each model/item, including failures.
    out = {}
    for row in rows:
        key = tuple(row[c] for c in key_cols)
        out[key] = row
    return out

def lexical():
    gold_rows = read("dataset/recovered_90_verbs.csv")
    gold = {r["verb"]: label(r["human_label"]) for r in gold_rows}
    assert len(gold) == 90 and all(gold.values()), "Expected 90 labeled verbs"
    iu = last_attempt(read("dataset/reallms_verb_predictions_final.csv"),
                      ("model_requested", "verb"))
    print("\\nLEXICAL TASK (90 verbs)")
    for model in MODELS:
        pairs = []
        for verb, human in gold.items():
            r = iu.get((model, verb))
            pred = label(r["prediction"]) if r and r.get("status") == "ok" else None
            if pred: pairs.append((human, pred))
        report(model, pairs, 90-len(pairs))
    qwen = {r["verb"]: r for r in read("result/qwen3_4b_effect_o_pilot_results.csv")}
    pairs = [(gold[v], label(qwen[v].get("model_label"))) for v in gold
             if v in qwen and label(qwen[v].get("model_label"))]
    report("Qwen3-4B", pairs, 90-len(pairs))
    consensus = []
    for verb, human in gold.items():
        predictions = []
        for model in MODELS:
            r = iu.get((model, verb))
            predictions.append(label(r["prediction"]) if r and r.get("status") == "ok" else None)
        if all(predictions) and len(set(predictions)) == 1 and predictions[0] != human:
            consensus.append((verb, human, predictions[0]))
    print("Four-IU-model consensus disagreements:", len(consensus))
    print("  Human Positive / unanimous Neutral:",
          sum(h == "Positive" and p == "Neutral" for _, h, p in consensus))

def contextual():
    inputs = {r["item_id"]: r for r in read("dataset/reallms_contextual_40_input.csv")}
    reviewer = {r["item_id"]: r for r in read("dataset/Disagreement_review - Loay.csv")}
    assert len(inputs) == 40 and len(reviewer) == 40, "Expected 40 items"
    iu = last_attempt(read("result/reallms_contextual_40_corrected_predictions.csv"),
                      ("model_requested", "item_id"))
    qwen = {r["item_id"]: r for r in read("result/qwen_contextual_predictions.csv")}
    print("\\nCONTEXTUAL TASK (40 items; third-reviewer labels)")
    for model in MODELS + ["Qwen3-4B"]:
        pairs = []
        for item, r in inputs.items():
            human = label(reviewer[item].get("reviewed_label"))
            if model == "Qwen3-4B":
                pred = label(qwen.get(item, {}).get("qwen_prediction"))
            else:
                record = iu.get((model, item))
                pred = label(record.get("prediction")) if record and record.get("status") == "ok" else None
            if human and pred: pairs.append((human, pred))
        report(model, pairs, 40-len(pairs))
    human_pairs = [(label(r.get("hamza_label_original")), label(r.get("mohamed_label_original")))
                   for r in reviewer.values()]
    human_pairs = [(a,b) for a,b in human_pairs if a and b]
    print("\\nINDEPENDENT HUMAN ANNOTATOR AGREEMENT")
    report("Hamza vs Mohamed", human_pairs, 40-len(human_pairs))
    corrections = [(r["item_id"], r.get("suggested_x",""), r.get("suggested_y",""),
                    r.get("final_x",""), r.get("final_y","")) for r in reviewer.values()
                   if (r.get("suggested_x",""),r.get("suggested_y","")) !=
                      (r.get("final_x",""),r.get("final_y",""))]
    print("Reviewer role changes relative to suggested roles:", len(corrections))
    for row in corrections: print(" ", row)

if __name__ == "__main__":
    lexical()
    contextual()
