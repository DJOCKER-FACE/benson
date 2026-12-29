"""onejev_onnx.py: CPU inference for OneJev1.6-0.8B's text decoder as one ONNX graph, with int8 projections.
Requires: onnxruntime>=1.31, tokenizers, numpy (no torch). Same prompt and readout as flide_onejev 0.1.7 (OmniJev/Flide,
Apache-2.0): one chat prompt per question, and the answer is the softmax of the output-head logits of its option letters
(A, B, ...) at the last token.

    from onejev_onnx import DecisionModel
    m = DecisionModel("model")                      # folder with model.onnx and tokenizer.json
    m.decide(state, {"q": {"type": "choice", "instructions": "...", "criteria": {"a": "...", "b": None}},
                     "u": {"type": "noul", "instructions": "Is ...?"}})
"""
import json
import os

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM_PROMPT = ("Apply the question to the state. Choose exactly one of the listed options. "
                 "Respond with only its uppercase letter, with no explanation or reasoning.")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
NOUL_INSTRUCTIONS = "Is the statement true, or is the answer to the question yes?"
NOUL_TRUE = "the statement is true / the answer is yes"
NOUL_FALSE = "the statement is false / the answer is no"
# What OneJev's chat template renders for a system turn, a user turn and the start of the answer, with thinking off.
TEMPLATE = ("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")
PAD = "<|endoftext|>"
# Questions of one call run as right-padded rows of one pass, in groups of at most BATCH_TOKENS tokens (rows x longest).
BATCH_TOKENS = 4096


class Unsupported(ValueError):
    pass


def _entry(e):
    if e is None:
        return ""
    return e.strip() if isinstance(e, str) else json.dumps(e, ensure_ascii=False, indent=2)


def render(state, question):
    """The prompt text of one question and the labels its letters stand for (flide_onejev's onejev-labels-v2)."""
    if question["type"] == "noul":
        instructions = _entry(question.get("instructions")) or NOUL_INSTRUCTIONS
        labels, descriptions = ["yes", "no"], [NOUL_TRUE, NOUL_FALSE]
    elif question["type"] == "choice":
        instructions = _entry(question.get("instructions")) or "Which option applies to the state?"
        labels = list(question["criteria"])
        descriptions = [question["criteria"][k] for k in labels]
    else:
        raise Unsupported("Unsupported question type " + str(question["type"]))
    if not 2 <= len(labels) <= len(LETTERS):
        raise Unsupported(f"{len(labels)} options: between 2 and {len(LETTERS)} are supported")
    lines = []
    for letter, name, description in zip(LETTERS, labels, descriptions):
        text = _entry(description)
        lines.append(f"{letter}. {name}: {text}" if text else f"{letter}. {name}")
    st = state if isinstance(state, str) else "" if state is None else json.dumps(state, ensure_ascii=False, indent=2)
    user = (f"<state>\n{st}\n</state>\n\nQuestion: {instructions}\n\nOptions:\n" + "\n".join(lines) + "\n\n"
            f"Answer with one letter: {', '.join(LETTERS[:len(labels)])}.")
    return TEMPLATE.format(system=SYSTEM_PROMPT, user=user), labels


class DecisionModel:
    def __init__(self, model_dir=os.path.join(HERE, "model"), threads=None, max_len=32768):
        so = ort.SessionOptions()
        # Benson tuning: all graph fusions on, one inter-op thread, no memory pattern, and let worker
        # threads spin briefly between the many small matmuls of a forward pass (about 15% faster here).
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_mem_pattern = False
        so.inter_op_num_threads = 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "1")
        if threads:
            so.intra_op_num_threads = int(threads)
        self.sess = ort.InferenceSession(os.path.join(model_dir, "model.onnx"), so, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.pad = self.tok.token_to_id(PAD)
        self.max_len = int(max_len)

    def _ids(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def _logits(self, prompts):
        """One forward pass over prompts as right-padded rows -> the 26 letter logits of each."""
        length = max(len(p) for p in prompts)
        ids = np.full((len(prompts), length), self.pad, np.int64)
        for row, p in enumerate(prompts):
            ids[row, :len(p)] = p
        lengths = np.array([len(p) for p in prompts], np.int64)
        return self.sess.run(None, {"input_ids": ids, "lengths": lengths})[0].astype(np.float64)

    @staticmethod
    def _batches(prompts):
        """Groups prompts of similar length into passes of at most BATCH_TOKENS padded tokens."""
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        batches, cur = [], []
        for i in order:
            if cur and (len(cur) + 1) * len(prompts[i]) > BATCH_TOKENS:
                batches.append(cur)
                cur = []
            cur.append(i)
        return batches + ([cur] if cur else [])

    def decide(self, state, questions):
        """questions: {key: {type: choice | noul, instructions, criteria}} -> {"answers": {...}, "usage": {"input_tokens": n}}"""
        rendered = [render(state, q) for q in questions.values()]
        prompts = [self._ids(text) for text, _ in rendered]
        for p in prompts:
            if len(p) > self.max_len:
                raise Unsupported(f"input longer than the {self.max_len}-token limit")
        logits = [None] * len(prompts)
        for batch in self._batches(prompts):
            for i, z in zip(batch, self._logits([prompts[i] for i in batch])):
                logits[i] = z
        answers = {}
        for (key, q), (_, labels), z in zip(questions.items(), rendered, logits):
            z = z[:len(labels)]
            p = np.exp(z - z.max())
            probs = dict(zip(labels, (p / p.sum()).tolist()))
            if q["type"] == "noul":
                answers[key] = {"type": "noul", "noul": probs["yes"]}
            else:
                answers[key] = {"type": "choice", "choice": max(probs, key=probs.get), "probabilities": probs}
        return {"model": "onejev1.6-0.8b-onnx-int8", "answers": answers,
                "usage": {"input_tokens": sum(len(p) for p in prompts)}}
