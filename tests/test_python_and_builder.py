#!/usr/bin/env python3
"""Tests Python zero-dependency bindings, CLI, Shadow Residualization, Procrustes fusion, presets, and build determinism."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import spinarc  # noqa: E402


def test_python_router_shadow_and_cli() -> None:
    spnx = spinarc.default_base_path()
    assert spnx.is_file(), f"Missing artifact: {spnx}"

    schema_alarm = {
        "name": "set_alarm",
        "description": "Set a morning alarm clock for a requested hour and minute",
        "parameters": {
            "type": "object",
            "properties": {
                "time": {"type": "string"},
                "days": {"type": "string", "enum": ["weekday", "weekend"]},
            },
        },
    }
    extracted = spinarc.extract_schema_text(schema_alarm)
    assert "set alarm" in extracted.lower() and "weekday" in extracted.lower()

    with spinarc.Router(alpha=0.05, audit_rate=0.0, scope_gate="bonferroni") as router:
        assert router.dim == 256
        reg = router.register_tools_batch(
            [
                "check my credit card and checking account balance",
                schema_alarm,
                "reconcile internal ledger endpoint ZQX9941_ALPHA",
                "reconcile internal ledger endpoint ZQX8823_OMEGA",
            ],
            requires_args=[False, True, True, True],
        )
        (t_bal, _), (t_alarm, _), (t_a, _), (t_b, _) = reg

        e_extra = router.append("what is my current bank account balance", t_bal)
        router.learn("wake me up at 7am tomorrow morning", t_alarm)
        cert = router.compact()
        assert 0.0 <= cert < 1e-2

        # Encode single + batch (pure Python and zero-copy NumPy)
        enc1 = router.encode("what is my current bank account balance")
        assert len(enc1.z) == 256 and enc1.hits > 0 and enc1.radius > 0.05
        z_mat, rad_vec, hit_vec = router.encode_batch(
            ["what is my current bank account balance", "wake me up at 7am tomorrow"],
            as_numpy=True,
        )
        assert z_mat.shape == (2, 256) and np.allclose(z_mat[0], np.asarray(enc1.z, dtype=np.float32), atol=1e-6)
        assert rad_vec.shape == (2,) and hit_vec.shape == (2,)

        # Enable zero-label Lexical Shadow Residualization + split-conformal heldout calibration
        router.enable_lexical_shadow()
        heldout_cal = [
            ("check my bank balance", t_bal),
            ("show checking balance", t_bal),
            ("card balance now", t_bal),
            ("current account balance", t_bal),
            ("how much money in checking", t_bal),
            ("set morning alarm for 6am", t_alarm),
            ("wake me at 8am weekday", t_alarm),
            ("alarm for 7:30am weekend", t_alarm),
            ("schedule alarm tomorrow", t_alarm),
            ("morning alarm clock", t_alarm),
            ("run endpoint ZQX9941_ALPHA", t_a),
            ("call ZQX9941_ALPHA", t_a),
            ("settle ledger ZQX9941_ALPHA", t_a),
            ("reconcile ZQX9941_ALPHA", t_a),
            ("trigger ZQX9941_ALPHA", t_a),
            ("run endpoint ZQX8823_OMEGA", t_b),
            ("call ZQX8823_OMEGA", t_b),
            ("settle ledger ZQX8823_OMEGA", t_b),
            ("reconcile ZQX8823_OMEGA", t_b),
            ("trigger ZQX8823_OMEGA", t_b),
        ]
        router.calibrate_heldout(heldout_cal, eps_set=0.10, eps_scope=0.10)
        pol = router.policy
        assert pol.calibrated and pol.gate_name == "bonferroni"

        d_retract = router.route("set an alarm for 7am — wait no, actually check my credit card balance")
        assert d_retract.tools[0] == t_bal

        # Rare unseen SKU disambiguation + causal retraction + OOS abstention under Lexical Shadow
        assert router.route("execute ZQX9941_ALPHA").tools[0] == t_a
        assert router.route("execute ZQX8823_OMEGA").tools[0] == t_b
        assert router.route("execute ZQX9941_ALPHA — wait no, actually ZQX8823_OMEGA").tools[0] == t_b
        assert router.route("quantum chromodynamics lattice gauge eigenvalues in spacetime").action == "ABSTAIN"

        ranked = router.rank("wake me up at 7am tomorrow", top_k=2)
        assert len(ranked) == 2 and ranked[0][0] == t_alarm

        clauses, abstained = router.route_clauses(
            "check my credit card balance and then set an alarm for 7am tomorrow"
        )
        assert not abstained
        clause_ids = {tid for tid, _ in clauses}
        assert t_bal in clause_ids and t_alarm in clause_ids

        # Heldout clause calibration + write_tools_json
        router.calibrate_clauses_heldout(
            [("check my credit card balance and set an alarm for 7am", [t_bal, t_alarm])],
            eps_set=0.20,
            eps_scope=0.50,
        )
        tools_json = spinarc.write_tools_json(
            d_retract,
            [
                {"name": "get_balance"},
                schema_alarm,
                {"name": "zqx9941"},
                {"name": "zqx8823"},
            ],
        )
        parsed_tools = json.loads(tools_json)
        assert isinstance(parsed_tools, list) and parsed_tools[0]["name"] == "get_balance"

        batch = router.route_batch(["what is my bank balance", "set an alarm for 7am"])
        assert len(batch) == 2 and batch[0].tools[0] == t_bal and batch[1].tools[0] == t_alarm

        router.unlearn(e_extra)
        assert router.compact() < 1e-2
        router.disable_lexical_shadow()

        with tempfile.TemporaryDirectory() as td:
            hp = Path(td) / "head.spnh"
            router.save(hp)
            with spinarc.Router(spnx) as r2:
                r2.load(hp)
                assert r2.route("what is my bank balance").tools[0] == t_bal

    # Test CLI subcommands: info, encode, route
    info_out = json.loads(subprocess.check_output(
        [sys.executable, "-m", "spinarc.cli", "info"],
        cwd=str(ROOT), text=True,
    ))
    assert info_out["dim"] == 256 and info_out["base_mib"] > 8.0

    enc_out = json.loads(subprocess.check_output(
        [sys.executable, "-m", "spinarc.cli", "encode", "--base", str(spnx), "--query", "check account balance"],
        cwd=str(ROOT), text=True,
    ))
    assert enc_out["dim"] == 256 and enc_out["hits"] > 0

    route_out = json.loads(subprocess.check_output(
        [
            sys.executable, "-m", "spinarc.cli", "route",
            "--base", str(spnx),
            "--tools", "check credit card balance", "get local weather forecast",
            "--query", "get weather forecast, actually check my credit card balance",
        ],
        cwd=str(ROOT), text=True,
    ))
    assert route_out["tools"][0]["id"] == 0


def test_python_shadow_residual_theorems() -> None:
    rng = np.random.default_rng(7)
    m_anc, n_q, dim, k_cls = 256, 32, 48, 6
    u_a = spinarc.shadow.unit_rows(rng.standard_normal((m_anc, dim)))
    q_a = spinarc.shadow.unit_rows(rng.standard_normal((n_q, dim)))
    protos_a = spinarc.shadow.unit_rows(rng.standard_normal((k_cls, dim)))

    # 1. Theorem 1: Isometric rotation B = A @ Q^T produces zero ensemble perturbation at finite M!
    q_orth, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    u_b = u_a @ q_orth.T
    q_b = q_a @ q_orth.T
    protos_b = protos_a @ q_orth.T

    s_single = spinarc.sequential_shadow_ensemble(
        [u_a], [q_a], [lambda x: x @ protos_a.T], beta=16.0, top_k=64
    )
    s_iso = spinarc.sequential_shadow_ensemble(
        [u_a, u_b], [q_a, q_b], [lambda x: x @ protos_a.T, lambda x: x @ protos_b.T], beta=16.0, top_k=64
    )
    # At B = Q A, rho_B == 1 and z_B + z_hat_A - z_hat_B == z_A, so s_iso == 2 * s_single identically!
    assert np.max(np.abs(s_iso - 2.0 * s_single)) < 1e-10

    # 2. Theorem 2: OOV zero-mass lexical vote produces exact 0.0 innovation!
    bridge = spinarc.ShadowBridge(u_a, beta=16.0, top_k=32)
    zero_votes = np.zeros((n_q, k_cls), dtype=np.float64)
    anc_votes = rng.uniform(0.0, 1.0, size=(m_anc, k_cls))
    innov_zero = bridge.vote_innovation(q_a, zero_votes, anc_votes)
    assert np.all(innov_zero == 0.0)

    # 3. Logit Shadow Distillation: shared affine bias (z_B = 2 * z_A + shift) cancels when u_A spans q_A!
    z_a_q = q_a @ protos_a.T
    z_a_u = u_a @ protos_a.T
    # Evaluate on anchor queries themselves (where p^A concentrates sharply at high beta)
    z_b_u = 2.5 * z_a_u + 3.0
    distilled = spinarc.logit_shadow_distill_targets(
        z_a_u[:8], z_b_u[:8], u_a, u_a[:8], z_b_u, gamma=0.5, beta=64.0, top_k=1
    )
    assert np.max(np.abs(distilled - z_a_u[:8])) < 1e-9


def test_deterministic_builder_presets_procrustes_and_table_shadow() -> None:
    rng = np.random.default_rng(42)
    texts = [
        f"get_weather_forecast city={c} unit=celsius tomorrow morning" if i % 2 == 0
        else f"transfer_bank_funds amount={10 * (i + 1)} recipient=account_{i % 7}"
        for i, c in enumerate(["tokyo", "osaka", "kyoto", "nagoya", "sapporo"] * 24)
    ]
    n = len(texts)
    c1 = rng.standard_normal((2, 96)).astype(np.float32)
    c2 = rng.standard_normal((2, 128)).astype(np.float32)
    labels = np.arange(n) % 2
    t1_emb = (c1[labels] + 0.25 * rng.standard_normal((n, 96))).astype(np.float32)
    t2_emb = (c2[labels] + 0.25 * rng.standard_normal((n, 128))).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        txt_p = td_p / "train.txt"
        txt_p.write_text("\n".join(texts), "utf-8")
        e1_p = td_p / "t1.npy"
        e2_p = td_p / "t2.npy"
        fused_p = td_p / "fused64.npy"
        np.save(e1_p, t1_emb)
        np.save(e2_p, t2_emb)

        # 1. Test whitened Orthogonal Procrustes multi-teacher fusion
        subprocess.check_call([
            sys.executable, str(ROOT / "tools" / "spinarc_build.py"), "fuse",
            "--teachers", str(e1_p), str(e2_p),
            "--weights", "0.65", "0.35",
            "--whiten-gammas", "0.0", "0.15",
            "--dim", "64",
            "--out", str(fused_p),
        ])
        fused = np.load(fused_p)
        assert fused.shape == (n, 64) and fused.dtype == np.float32

        # 2. Test byte-for-bit multi-thread determinism (--threads 1 vs --threads 4)
        b_t1 = td_p / "base_t1.spnx"
        b_t4 = td_p / "base_t4.spnx"
        pca_p = td_p / "pca.npz"
        for threads, out_b in [(1, b_t1), (4, b_t4)]:
            subprocess.check_call([
                sys.executable, str(ROOT / "tools" / "spinarc_build.py"), "base",
                "--texts", str(txt_p), "--embeddings", str(fused_p),
                "--dim", "64", "--max-rows", "400", "--threads", str(threads),
                "--preset", "tool-schema", "--save-pca", str(pca_p),
                "--out", str(out_b),
            ])
        h1 = hashlib.sha256(b_t1.read_bytes()).hexdigest()
        h4 = hashlib.sha256(b_t4.read_bytes()).hexdigest()
        assert h1 == h4, f"Non-deterministic build across thread counts: {h1} != {h4}"

        # 3. Test --preset nl-fewshot (U+B) + --preset tool-schema (U+B+S) + Dual-Table Shadow Residual fusion!
        b_nl = td_p / "base_nl.spnx"
        pca_nl = td_p / "pca_nl.npz"
        subprocess.check_call([
            sys.executable, str(ROOT / "tools" / "spinarc_build.py"), "base",
            "--texts", str(txt_p), "--embeddings", str(fused_p),
            "--dim", "64", "--max-rows", "5000", "--threads", "2",
            "--preset", "nl-fewshot", "--save-pca", str(pca_nl),
            "--out", str(b_nl),
        ])
        b_full = td_p / "base_full.spnx"
        pca_full = td_p / "pca_full.npz"
        subprocess.check_call([
            sys.executable, str(ROOT / "tools" / "spinarc_build.py"), "base",
            "--texts", str(txt_p), "--embeddings", str(fused_p),
            "--dim", "64", "--max-rows", "5000", "--threads", "2",
            "--preset", "tool-schema", "--save-pca", str(pca_full),
            "--out", str(b_full),
        ])
        n_keys_nl = len(np.load(pca_nl)["keys"])
        n_keys_full = len(np.load(pca_full)["keys"])
        assert 0 < n_keys_nl < n_keys_full

        with spinarc.Router(b_nl) as r_dual:
            r_dual.register_tools_batch([
                "get_weather_forecast city=tokyo unit=celsius",
                "transfer_bank_funds amount=50 recipient=account_1",
            ])
            r_dual.enable_table_shadow(b_full, anchors=texts[:64])
            r_dual.enable_lexical_shadow(anchors=texts[:64])
            dec = r_dual.route("get_weather_forecast city=kyoto tomorrow morning")
            assert dec.tools[0] == 0
            r_dual.disable_table_shadow()
            r_dual.disable_lexical_shadow()

        # 4. Test Student-Shadow Boosting Distillation (`spinarc_build.py boost`) + byte-identical thread determinism!
        boost_t1 = td_p / "boost_t1.spnx"
        boost_t4 = td_p / "boost_t4.spnx"
        for threads, out_boost in [(1, boost_t1), (4, boost_t4)]:
            subprocess.check_call([
                sys.executable, str(ROOT / "tools" / "spinarc_build.py"), "boost",
                "--primary-base", str(b_nl),
                "--texts", str(txt_p), "--embeddings", str(e2_p),
                "--dim", "64", "--max-rows", "128", "--threads", str(threads),
                "--preset", "tool-schema",
                "--out", str(out_boost),
            ])
        assert hashlib.sha256(boost_t1.read_bytes()).hexdigest() == hashlib.sha256(boost_t4.read_bytes()).hexdigest()
        with spinarc.Router(b_nl) as r_boost:
            r_boost.register_tools_batch([
                "get_weather_forecast city=tokyo unit=celsius",
                "transfer_bank_funds amount=50 recipient=account_1",
            ])
            r_boost.enable_table_shadow(boost_t1, anchors=texts[:64])
            assert r_boost.route("get_weather_forecast city=sapporo tomorrow morning").tools[0] == 0

        d_out = td_p / "tenant.spnd"
        subprocess.check_call([
            sys.executable, str(ROOT / "tools" / "spinarc_build.py"), "delta",
            "--base", str(b_t1), "--load-pca", str(pca_p),
            "--texts", str(txt_p), "--embeddings", str(fused_p),
            "--max-delta-rows", "64", "--threads", "2",
            "--out", str(d_out),
        ])
        with spinarc.Router(b_t1, d_out) as r_delta:
            tid, _ = r_delta.register_tool("get weather forecast for tokyo tomorrow")
            assert r_delta.route("get weather forecast city=tokyo").tools[0] == tid


if __name__ == "__main__":
    test_python_router_shadow_and_cli()
    test_python_shadow_residual_theorems()
    test_deterministic_builder_presets_procrustes_and_table_shadow()
    print("PASSED: Python bindings, CLI, Shadow Residualization, Procrustes teacher fusion, presets, and deterministic builds!")
