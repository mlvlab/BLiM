"""CPU-only regression tests of the active BLiM evaluation path.

Only unrelated model/training imports are replaced; get_recall and val_one_epoch
are imported from the actual training_utils module. Model retrieval is supplied
synthetic scores at the evaluation boundary.
"""
import contextlib
import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch


def load_training_utils():
    source = Path(os.environ.get(
        "BLIM_TRAINING_UTILS", str(Path(__file__).resolve().parents[1] / "training_utils.py")
    ))
    utils = types.ModuleType("util")
    utils.__path__ = []
    misc = types.ModuleType("util.misc")
    misc.is_main_process = lambda: True
    metrics = types.ModuleType("util.metrics")
    lr_sched = types.ModuleType("util.lr_sched")
    retrieval = types.ModuleType("retrieval_utils")
    retrieval.evaluation = None
    videochat = types.ModuleType("videochat_flash")
    videochat.__path__ = []
    conversation = types.ModuleType("videochat_flash.conversation")
    conversation.IMAGE_TOKEN_ID = -200
    tqdm = types.ModuleType("tqdm")
    tqdm.tqdm = lambda data: data
    modules = {
        "util": utils, "util.misc": misc, "util.metrics": metrics,
        "util.lr_sched": lr_sched, "retrieval_utils": retrieval,
        "videochat_flash": videochat, "videochat_flash.conversation": conversation,
        "tqdm": tqdm,
    }
    with patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location("blim_training_utils_test", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


MOD = load_training_utils()


def oracle(scores, ids, k):
    """Independent per-query rank calculation without numpy sorting."""
    if scores is None:
        return 0.0
    successes = 0
    for i, row in enumerate(scores):
        relevant = ids[i] if isinstance(ids[i], (list, tuple)) else [ids[i]]
        ordered = sorted(range(len(row)), key=lambda j: (row[j], j), reverse=True)
        successes += bool(set(relevant).intersection(ordered[:k]))
    return round(100.0 * successes / len(scores), 2)


class RecallTests(unittest.TestCase):
    def assert_oracle(self, t2v, v2t, t_ids, v_ids):
        got = MOD.get_recall(t2v, v2t, t_ids, v_ids)
        for label, scores, ids in (("t2v", t2v, t_ids), ("v2t", v2t, v_ids)):
            for k in (1, 5, 10):
                self.assertEqual(got[f"{label}_r{k}"], oracle(scores, ids, k))
        return got

    def test_zero_and_shift_perfect_retrieval(self):
        for n in range(2, 12):
            with self.subTest(n=n):
                scores = np.eye(n)
                ids = dict(enumerate(range(n)))
                r = self.assert_oracle(scores, scores, ids, ids)
                self.assertEqual(r["r_mean"], 100.0)
                self.assertEqual(r, MOD.get_recall(scores + 1, scores + 1, ids, ids))

    def test_zero_and_shift_imperfect_retrieval(self):
        scores = np.array([[0., -1., 2.], [-2., 0., -1.]])
        t_ids = {0: 0, 1: 1}
        v_ids = {0: [0, 1], 1: 0, 2: []}
        actual = self.assert_oracle(scores, scores.T, t_ids, v_ids)
        self.assertEqual(actual, self.assert_oracle(scores + 6, scores.T + 6, t_ids, v_ids))

    def test_absent_and_all_zero_distinct(self):
        scores = np.zeros((3, 3))
        ids = {0: 0, 1: 1, 2: 2}
        actual = MOD.get_recall(None, scores, ids, ids)
        self.assertEqual(actual["t2v_r_mean"], 0.0)
        self.assertEqual(actual["v2t_r1"], 33.33)
        self.assertEqual(actual["v2t_r5"], 100.0)
        self.assertEqual(MOD.get_recall(scores, scores, ids, ids),
                         MOD.get_recall(scores + 1, scores + 1, ids, ids))
        self.assertEqual(MOD.get_recall(None, None, ids, ids)["r_mean"], 0.0)

    def test_ties_across_cutoffs(self):
        scores = np.zeros((12, 12))
        ids = {i: i for i in range(12)}
        self.assert_oracle(scores, scores, ids, ids)
        self.assert_oracle(np.zeros((1, 12)), None, {0: 11}, {})

    def test_singleton(self):
        self.assertEqual(self.assert_oracle([[0.]], None, {0: 0}, {})["t2v_r1"], 100.0)

    def test_multiple_relevant_candidates(self):
        scores = np.array([[5, 3, 2, 1], [4, 3, 1, 2], [8, 3, 1, 6]])
        self.assert_oracle(scores, None, {0: [1, 3], 1: [2, 0], 2: []}, {})

    def test_numpy_integer_ids(self):
        self.assert_oracle(np.array([[1., 2.]]), None, {0: np.int64(1)}, {})

    def test_invalid_score_shape(self):
        for scores, ids in (
            (np.array([]), {}),
            (np.empty((0, 3)), {}),
            (np.empty((3, 0)), {0: 0, 1: 0, 2: 0}),
            (np.ones((1, 3)), {0: 0, 1: 1}),
            (np.ones((1, 1, 1)), {0: 0}),
        ):
            with self.subTest(shape=scores.shape):
                with self.assertRaises(ValueError):
                    MOD.get_recall(scores, None, ids, {})

    def test_nonfinite_rejected_in_either_direction(self):
        for bad in [np.nan, np.inf, -np.inf]:
            scores = np.array([[1., bad]])
            with self.assertRaises(ValueError):
                MOD.get_recall(scores, None, {0: 0}, {})
            with self.assertRaises(ValueError):
                MOD.get_recall(None, scores, {}, {0: 0})

    def test_invalid_ground_truth_id(self):
        for bad in [-1, 2, [0, 2]]:
            with self.assertRaises(ValueError):
                MOD.get_recall(np.array([[1., 2.]]), None, {0: bad}, {})

    def test_untied_nonzero_random_oracle(self):
        rng = np.random.default_rng(204)
        for i in range(200):
            n = int(rng.integers(1, 17))
            m = int(rng.integers(1, 17))
            scores = rng.random((n, m)) + 1
            t_ids = {j: int(rng.integers(0, m)) for j in range(n)}
            v_ids = {j: [int(rng.integers(0, n)), int(rng.integers(0, n))] for j in range(m)}
            self.assert_oracle(scores, scores.T, t_ids, v_ids)


    def test_random_ties_zeros_and_shift_oracle(self):
        rng = np.random.default_rng(205)
        for i in range(200):
            n = int(rng.integers(1, 17))
            m = int(rng.integers(1, 17))
            scores = rng.integers(-3, 4, size=(n, m))
            t_ids = {j: int(rng.integers(0, m)) for j in range(n)}
            v_ids = {j: [int(rng.integers(0, n)), int(rng.integers(0, n))] for j in range(m)}
            actual = self.assert_oracle(scores, scores.T, t_ids, v_ids)
            self.assertEqual(actual, self.assert_oracle(scores + 5, scores.T + 5, t_ids, v_ids))


class ValOneEpochTests(unittest.TestCase):
    def run_eval(self, zero_shot, cpn):
        n = 4
        # Deliberately include legitimate zeros in all computed
        # stages, while absent stages are actually absent dictionary keys.
        eye = np.eye(n)
        t2v = {"internvideo2": eye, "query_likelihood": eye}
        v2t = {"internvideo2": eye, "candidate_likelihood": eye}
        if not zero_shot:
            t2v["candidate_likelihood"] = eye
            v2t["query_likelihood"] = eye
        if cpn:
            v2t["candidate_prior"] = np.zeros_like(eye)
            if not zero_shot:
                t2v["candidate_prior"] = np.zeros_like(eye)
        args = types.SimpleNamespace(
            resume="" if zero_shot else "checkpoint", eval=True,
            cpn=cpn, alpha=[0.0, 0.0], c=[0.5, 0.5, 0.5, 0.5],
        )
        data_loader = types.SimpleNamespace(dataset=list(range(n)))
        # Skip CUDA autocast only: no model or CUDA operations are run.
        with patch.object(MOD, "evaluation", return_value=(t2v, v2t)), patch.object(
            MOD.torch, "autocast", side_effect=lambda **kw: contextlib.nullcontext()
        ):
            actual = MOD.val_one_epoch(None, data_loader, None, torch.device("cpu"), 0, None, args=args)
        self.assertEqual(actual["internvideo2"]["r_mean"], 100.0)
        self.assertEqual(actual["query_likelihood"]["t2v_r1"], 100.0)
        self.assertEqual(actual["candidate_likelihood"]["v2t_r1"], 100.0)
        self.assertEqual(actual["query_likelihood"]["v2t_r1"], 0.0 if zero_shot else 100.0)
        self.assertEqual(actual["candidate_likelihood"]["t2v_r1"], 0.0 if zero_shot else 100.0)
        self.assertEqual(actual["blim"]["r_mean"], 100.0)
        if cpn:
            self.assertEqual(actual["cpn_candidate_likelihood"]["v2t_r1"], 100.0)
            self.assertEqual(actual["cpn_candidate_likelihood"]["t2v_r1"], 0.0 if zero_shot else 100.0)
        else:
            self.assertNotIn("cpn_candidate_likelihood", actual)

    def test_nonzero_prior_and_blend_coefficients(self):
        rng = np.random.default_rng(206)
        n = 6
        ids = dict(enumerate(range(n)))
        for zero_shot in (True, False):
            for cpn in (True, False):
                t2v = {"internvideo2": rng.random((n, n)), "query_likelihood": rng.random((n, n))}
                v2t = {"internvideo2": rng.random((n, n)), "candidate_likelihood": rng.random((n, n))}
                if not zero_shot:
                    t2v["candidate_likelihood"] = rng.random((n, n))
                    v2t["query_likelihood"] = rng.random((n, n))
                if cpn:
                    v2t["candidate_prior"] = rng.random((n, n))
                    if not zero_shot:
                        t2v["candidate_prior"] = rng.random((n, n))
                args = types.SimpleNamespace(
                    resume="" if zero_shot else "checkpoint", eval=True,
                    cpn=cpn, alpha=[0.3, 0.7], c=[0.4, 0.6, 0.2, 0.8],
                )
                data_loader = types.SimpleNamespace(dataset=list(range(n)))
                with patch.object(MOD, "evaluation", return_value=(t2v, v2t)), patch.object(
                    MOD.torch, "autocast", side_effect=lambda **kw: contextlib.nullcontext()
                ):
                    actual = MOD.val_one_epoch(None, data_loader, None, torch.device("cpu"), 0, None, args=args)
                ct = t2v["candidate_likelihood"] if not zero_shot else None
                cv = v2t["candidate_likelihood"]
                if cpn:
                    ct = ct - 0.3 * t2v["candidate_prior"] if ct is not None else None
                    cv = cv - 0.7 * v2t["candidate_prior"]
                blend_t = 0.2 * (0.4 * t2v["query_likelihood"] + 0.6 * (ct if ct is not None else 0)) + 0.8 * t2v["internvideo2"]
                blend_v = 0.8 * (0.6 * v2t["query_likelihood"] + 0.4 * cv if not zero_shot else cv) + 0.2 * v2t["internvideo2"]
                for k in (1, 5, 10):
                    self.assertEqual(actual["blim"][f"t2v_r{k}"], oracle(blend_t, ids, k))
                    self.assertEqual(actual["blim"][f"v2t_r{k}"], oracle(blend_v, ids, k))
                    if cpn:
                        self.assertEqual(actual["cpn_candidate_likelihood"][f"t2v_r{k}"], oracle(ct, ids, k))
                        self.assertEqual(actual["cpn_candidate_likelihood"][f"v2t_r{k}"], oracle(cv, ids, k))

    def test_zero_shot_cpn(self):
        self.run_eval(True, True)

    def test_zero_shot_no_cpn(self):
        self.run_eval(True, False)

    def test_finetuned_cpn(self):
        self.run_eval(False, True)

    def test_finetuned_no_cpn(self):
        self.run_eval(False, False)


if __name__ == "__main__":
    unittest.main()
