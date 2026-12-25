"""Zero-dependency ctypes bindings to Spinarc's C11 ABI (`include/spinarc/spinarc.h`)."""

from __future__ import annotations

import ctypes as C
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

ABSTAIN = 0
SHORTLIST = 1
DIRECT = 2
_ACTION_NAMES = {ABSTAIN: "ABSTAIN", SHORTLIST: "SHORTLIST", DIRECT: "DIRECT"}

FLAG_NO_EVIDENCE = 1 << 0
FLAG_NO_TOOLS = 1 << 1
FLAG_OUT_OF_SCOPE = 1 << 2
FLAG_LOW_CONFIDENCE = 1 << 3
FLAG_WARMUP = 1 << 4
FLAG_AUDITED = 1 << 5
FLAG_NEGATION = 1 << 6
FLAG_ARGS_UNRESOLVED = 1 << 7
FLAG_YOUNG_TOOL = 1 << 8
FLAG_UNCALIBRATED = 1 << 9
FLAG_LIST_CUT = 1 << 10
FLAG_TEXT_CUT = 1 << 11
FLAG_WEAK_SCOPE = 1 << 12

SAME_TYPE_ARGS = 1
REQUIRES_ARGS = 2

GATE_ENERGY = 0
GATE_PROTOTYPE = 1
GATE_BONFERRONI_DUAL = 2
_GATE_NAMES = {
    GATE_ENERGY: "energy",
    GATE_PROTOTYPE: "prototype",
    GATE_BONFERRONI_DUAL: "bonferroni",
}
_GATE_MAP = {
    "energy": GATE_ENERGY,
    "prototype": GATE_PROTOTYPE,
    "proto": GATE_PROTOTYPE,
    "bonferroni": GATE_BONFERRONI_DUAL,
    "dual": GATE_BONFERRONI_DUAL,
    GATE_ENERGY: GATE_ENERGY,
    GATE_PROTOTYPE: GATE_PROTOTYPE,
    GATE_BONFERRONI_DUAL: GATE_BONFERRONI_DUAL,
}


class SpinarcError(RuntimeError):
    """Raised when a Spinarc C11 call returns a non-zero status code."""

    def __init__(self, status: int, status_name: str, op: str) -> None:
        super().__init__(f"{op} failed with status {status} ({status_name})")
        self.status = status
        self.status_name = status_name


class _CDecision(C.Structure):
    _fields_ = [
        ("action", C.c_uint32),
        ("flags", C.c_uint32),
        ("n_tools", C.c_uint32),
        ("calibration", C.c_uint32),
        ("epoch", C.c_uint64),
        ("confidence", C.c_float),
        ("p1", C.c_float),
        ("energy", C.c_float),
        ("radius", C.c_float),
        ("probs", C.c_float * 16),
        ("tools", C.c_uint16 * 16),
    ]


class _CPolicyInfo(C.Structure):
    _fields_ = [
        ("direct_above", C.c_float),
        ("energy_min", C.c_float),
        ("proto_min", C.c_float),
        ("set_quantile", C.c_float * 6),
        ("audit_rate", C.c_float),
        ("min_direct_shots", C.c_uint32),
        ("calibrated", C.c_uint32),
        ("weak_energy", C.c_uint32),
        ("gate_mode", C.c_uint32),
    ]


@dataclass(frozen=True)
class Decision:
    """Immutable routing decision returned by `Router.route()` and `Router.route_batch()`."""

    action: str
    action_code: int
    flags: int
    tools: tuple[int, ...]
    probs: tuple[float, ...]
    confidence: float
    p1: float
    energy: float
    radius: float
    calibration: bool
    epoch: int
    _raw: _CDecision

    @classmethod
    def _from_c(cls, raw: _CDecision) -> "Decision":
        cp = _CDecision()
        C.memmove(C.byref(cp), C.byref(raw), C.sizeof(_CDecision))
        n = min(int(cp.n_tools), 16)
        return cls(
            action=_ACTION_NAMES.get(int(cp.action), "ABSTAIN"),
            action_code=int(cp.action),
            flags=int(cp.flags),
            tools=tuple(int(cp.tools[i]) for i in range(n)),
            probs=tuple(float(cp.probs[i]) for i in range(n)),
            confidence=float(cp.confidence),
            p1=float(cp.p1),
            energy=float(cp.energy),
            radius=float(cp.radius),
            calibration=bool(cp.calibration),
            epoch=int(cp.epoch),
            _raw=cp,
        )


@dataclass(frozen=True)
class EncodingResult:
    """Unit vector `z`, pre-normalization `radius`, and matched feature `hits` from `Router.encode()`."""

    z: tuple[float, ...]
    radius: float
    hits: int


@dataclass(frozen=True)
class PolicyInfo:
    """Snapshot of the router's active conformal selective-triage thresholds and scope-gate configuration."""

    direct_above: float
    energy_min: float
    proto_min: float
    set_quantile: tuple[float, ...]
    audit_rate: float
    min_direct_shots: int
    calibrated: bool
    weak_energy: bool
    gate_mode: int
    gate_name: str

    @classmethod
    def _from_c(cls, raw: _CPolicyInfo) -> "PolicyInfo":
        gm = int(raw.gate_mode)
        return cls(
            direct_above=float(raw.direct_above),
            energy_min=float(raw.energy_min),
            proto_min=float(raw.proto_min),
            set_quantile=tuple(float(raw.set_quantile[i]) for i in range(6)),
            audit_rate=float(raw.audit_rate),
            min_direct_shots=int(raw.min_direct_shots),
            calibrated=bool(raw.calibrated),
            weak_energy=bool(raw.weak_energy),
            gate_mode=gm,
            gate_name=_GATE_NAMES.get(gm, "energy"),
        )


_LIB_CACHE: C.CDLL | None = None


def _load_lib() -> C.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent
    ext = ".dylib" if platform.system() == "Darwin" else (".dll" if os.name == "nt" else ".so")

    candidates = []
    if env_lib := os.environ.get("SPINARC_LIB_PATH"):
        candidates.append(Path(env_lib))
    candidates.extend([
        pkg_dir / "_lib" / f"libspinarc{ext}",
        repo_root / "build" / f"libspinarc{ext}",
    ])
    for cand in candidates:
        if cand.is_file():
            _LIB_CACHE = _bind_signatures(C.CDLL(str(cand)))
            return _LIB_CACHE

    inc_dir = repo_root / "include"
    c_src = repo_root / "src" / "c_api.cpp"
    if (inc_dir / "spinarc" / "spinarc.hpp").is_file() and c_src.is_file():
        h = hashlib.sha256()
        for hp in sorted((inc_dir / "spinarc").glob("*")):
            if hp.is_file():
                h.update(hp.read_bytes())
        h.update(c_src.read_bytes())
        digest = h.hexdigest()[:16]
        cache_dir = Path(tempfile.gettempdir()) / "spinarc_py_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"libspinarc_{digest}{ext}"
        if not so_path.is_file():
            tmp_so = cache_dir / f"libspinarc_{digest}.{os.getpid()}{ext}"
            cxx = os.environ.get("CXX", "clang++" if platform.system() == "Darwin" else "g++")
            cmd = [
                cxx, "-std=c++17", "-O3", "-march=native", "-ffp-contract=off",
                "-shared", "-fPIC", "-pthread", f"-I{inc_dir}", str(c_src), "-o", str(tmp_so),
            ]
            subprocess.check_call(cmd)
            tmp_so.replace(so_path)
        _LIB_CACHE = _bind_signatures(C.CDLL(str(so_path)))
        return _LIB_CACHE

    raise RuntimeError("Could not locate libspinarc shared library or include/spinarc headers.")


def _bind_signatures(lib: C.CDLL) -> C.CDLL:
    lib.spn_status_name.argtypes = [C.c_int]
    lib.spn_status_name.restype = C.c_char_p
    lib.spn_base_open.argtypes = [C.c_char_p, C.POINTER(C.c_void_p)]
    lib.spn_base_open.restype = C.c_int
    lib.spn_base_close.argtypes = [C.c_void_p]
    lib.spn_base_close.restype = None

    lib.spn_router_open.argtypes = [C.c_void_p, C.c_char_p, C.c_double, C.c_float, C.POINTER(C.c_void_p)]
    lib.spn_router_open.restype = C.c_int
    lib.spn_router_close.argtypes = [C.c_void_p]
    lib.spn_router_close.restype = None
    lib.spn_router_save.argtypes = [C.c_void_p, C.c_char_p]
    lib.spn_router_save.restype = C.c_int
    lib.spn_router_load.argtypes = [C.c_void_p, C.c_char_p]
    lib.spn_router_load.restype = C.c_int

    lib.spn_register_route.argtypes = [
        C.c_void_p, C.c_char_p, C.c_size_t, C.c_uint32, C.c_int32,
        C.POINTER(C.c_uint32), C.POINTER(C.c_uint64),
    ]
    lib.spn_register_route.restype = C.c_int
    lib.spn_register_route_json.argtypes = lib.spn_register_route.argtypes
    lib.spn_register_route_json.restype = C.c_int
    lib.spn_register_routes_batch.argtypes = [
        C.c_void_p, C.c_char_p, C.POINTER(C.c_uint32),
        C.POINTER(C.c_uint32), C.POINTER(C.c_int32), C.POINTER(C.c_uint8),
        C.c_size_t, C.POINTER(C.c_uint32), C.POINTER(C.c_uint64),
    ]
    lib.spn_register_routes_batch.restype = C.c_int
    lib.spn_remove_route.argtypes = [C.c_void_p, C.c_uint32]
    lib.spn_remove_route.restype = C.c_int

    lib.spn_learn.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.c_uint32, C.POINTER(C.c_uint64)]
    lib.spn_learn.restype = C.c_int
    lib.spn_append.argtypes = lib.spn_learn.argtypes
    lib.spn_append.restype = C.c_int
    lib.spn_unlearn.argtypes = [C.c_void_p, C.c_uint64]
    lib.spn_unlearn.restype = C.c_int
    lib.spn_compact.argtypes = [C.c_void_p, C.c_float, C.POINTER(C.c_double)]
    lib.spn_compact.restype = C.c_int

    lib.spn_enable_lexical_shadow.argtypes = [
        C.c_void_p, C.c_char_p, C.POINTER(C.c_uint32), C.c_size_t,
        C.c_float, C.c_float, C.c_uint32, C.c_float,
    ]
    lib.spn_enable_lexical_shadow.restype = C.c_int
    lib.spn_disable_lexical_shadow.argtypes = [C.c_void_p]
    lib.spn_disable_lexical_shadow.restype = C.c_int
    lib.spn_enable_table_shadow.argtypes = [
        C.c_void_p, C.c_void_p, C.c_char_p, C.c_char_p, C.POINTER(C.c_uint32),
        C.c_size_t, C.c_float, C.c_float, C.c_uint32,
    ]
    lib.spn_enable_table_shadow.restype = C.c_int
    lib.spn_disable_table_shadow.argtypes = [C.c_void_p]
    lib.spn_disable_table_shadow.restype = C.c_int

    lib.spn_set_scope_gate.argtypes = [C.c_void_p, C.c_uint32]
    lib.spn_set_scope_gate.restype = C.c_int
    lib.spn_calibrate.argtypes = [C.c_void_p]
    lib.spn_calibrate.restype = C.c_int
    lib.spn_calibrate_heldout.argtypes = [
        C.c_void_p, C.c_char_p, C.POINTER(C.c_uint32),
        C.POINTER(C.c_uint32), C.POINTER(C.c_uint32), C.c_size_t,
        C.c_double, C.c_double, C.c_int,
    ]
    lib.spn_calibrate_heldout.restype = C.c_int
    lib.spn_get_policy.argtypes = [C.c_void_p, C.POINTER(_CPolicyInfo)]
    lib.spn_get_policy.restype = C.c_int
    lib.spn_record_outcome.argtypes = [C.c_void_p, C.POINTER(_CDecision), C.c_int]
    lib.spn_record_outcome.restype = C.c_int

    lib.spn_route.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.POINTER(_CDecision)]
    lib.spn_route.restype = C.c_int
    lib.spn_route_batch.argtypes = [
        C.c_void_p, C.c_char_p, C.POINTER(C.c_uint32), C.c_size_t, C.POINTER(_CDecision),
    ]
    lib.spn_route_batch.restype = C.c_int
    lib.spn_rank.argtypes = [
        C.c_void_p, C.c_char_p, C.c_size_t,
        C.POINTER(C.c_uint32), C.POINTER(C.c_float), C.c_size_t, C.POINTER(C.c_size_t),
    ]
    lib.spn_rank.restype = C.c_int
    lib.spn_route_clauses.argtypes = [
        C.c_void_p, C.c_char_p, C.c_size_t,
        C.POINTER(C.c_uint32), C.POINTER(C.c_float), C.c_size_t, C.POINTER(C.c_int), C.POINTER(C.c_size_t),
    ]
    lib.spn_route_clauses.restype = C.c_int

    lib.spn_router_dim.argtypes = [C.c_void_p]
    lib.spn_router_dim.restype = C.c_uint32
    lib.spn_encode.argtypes = [
        C.c_void_p, C.c_char_p, C.c_size_t,
        C.POINTER(C.c_float), C.POINTER(C.c_float), C.POINTER(C.c_uint32),
    ]
    lib.spn_encode.restype = C.c_int
    lib.spn_encode_batch.argtypes = [
        C.c_void_p, C.c_char_p, C.POINTER(C.c_uint32), C.c_size_t,
        C.POINTER(C.c_float), C.POINTER(C.c_float), C.POINTER(C.c_uint32),
    ]
    lib.spn_encode_batch.restype = C.c_int

    lib.spn_extract_schema_text.argtypes = [C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t]
    lib.spn_extract_schema_text.restype = C.c_size_t
    lib.spn_write_tools_json.argtypes = [
        C.POINTER(_CDecision), C.POINTER(C.c_char_p), C.c_size_t, C.c_char_p, C.c_size_t,
    ]
    lib.spn_write_tools_json.restype = C.c_size_t
    return lib


def _check(lib: C.CDLL, st: int, op: str) -> None:
    if st != 0:
        raw_name = lib.spn_status_name(st)
        name = raw_name.decode("utf-8") if raw_name else "unknown"
        raise SpinarcError(st, name, op)


def _pack_utf8(texts: Sequence[str]) -> tuple[bytes, Any]:
    n = len(texts)
    encoded = [t.encode("utf-8") for t in texts]
    offs = (C.c_uint32 * (n + 1))()
    cur = 0
    offs[0] = 0
    for i, b in enumerate(encoded):
        cur += len(b)
        offs[i + 1] = cur
    return b"".join(encoded), offs


_DEFAULT_MODEL_FILENAME = "spinarc_v1_4teacher_fusion.spnx"


def default_base_path() -> Path:
    """Returns the path to the bundled `8.28 MiB` 4-teacher `.spnx` base model."""
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "_data" / _DEFAULT_MODEL_FILENAME,
        pkg_dir.parent / "artifacts" / _DEFAULT_MODEL_FILENAME,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Bundled base model '{_DEFAULT_MODEL_FILENAME}' not found; pass an explicit base_path to spinarc.Router(...)."
    )


def extract_schema_text(schema: str | dict[str, Any]) -> str:
    """Extracts normalized routing text from an OpenAI / MCP function-calling JSON schema."""
    lib = _load_lib()
    raw = (json.dumps(schema, ensure_ascii=False) if isinstance(schema, dict) else schema).encode("utf-8")
    need = int(lib.spn_extract_schema_text(raw, len(raw), None, 0))
    if need == 0:
        return ""
    buf = C.create_string_buffer(need + 1)
    lib.spn_extract_schema_text(raw, len(raw), buf, need + 1)
    return buf.value.decode("utf-8")


def write_tools_json(decision: Decision, tool_schemas: Sequence[str | dict[str, Any]]) -> str:
    """Serializes the shortlisted tool JSON schemas selected by `decision` into a compact JSON array."""
    lib = _load_lib()
    n_tools = len(tool_schemas)
    encoded = [
        (json.dumps(s, ensure_ascii=False) if isinstance(s, dict) else s).encode("utf-8")
        for s in tool_schemas
    ]
    c_arr = (C.c_char_p * n_tools)(*encoded)
    need = int(lib.spn_write_tools_json(C.byref(decision._raw), c_arr, n_tools, None, 0))
    if need == 0:
        return "[]"
    buf = C.create_string_buffer(need + 1)
    lib.spn_write_tools_json(C.byref(decision._raw), c_arr, n_tools, buf, need + 1)
    return buf.value.decode("utf-8")


class Router:
    """Microsecond CPU tool & intent router with online `LiveHead` and conformal selective triage."""

    def __init__(
        self,
        base_path: str | os.PathLike[str] | None = None,
        delta_path: str | os.PathLike[str] | None = None,
        *,
        alpha: float = 0.02,
        audit_rate: float = 0.05,
        scope_gate: str | int = "energy",
    ) -> None:
        self._lib = _load_lib()
        self._base_ptr = C.c_void_p()
        self._router_ptr = C.c_void_p()
        resolved_base = default_base_path() if base_path is None else base_path
        b_bytes = os.fsencode(os.fspath(resolved_base))
        d_bytes = os.fsencode(os.fspath(delta_path)) if delta_path is not None else None
        _check(self._lib, self._lib.spn_base_open(b_bytes, C.byref(self._base_ptr)), "spn_base_open")
        try:
            _check(
                self._lib,
                self._lib.spn_router_open(self._base_ptr, d_bytes, float(alpha), float(audit_rate), C.byref(self._router_ptr)),
                "spn_router_open",
            )
            if scope_gate != "energy" and scope_gate != GATE_ENERGY:
                self.set_scope_gate(scope_gate)
        except Exception:
            if self._base_ptr.value:
                self._lib.spn_base_close(self._base_ptr)
                self._base_ptr = C.c_void_p()
            raise

    def close(self) -> None:
        if getattr(self, "_router_ptr", None) and self._router_ptr.value:
            self._lib.spn_router_close(self._router_ptr)
            self._router_ptr = C.c_void_p()
        if getattr(self, "_sec_base_ptr", None) and self._sec_base_ptr.value:
            self._lib.spn_base_close(self._sec_base_ptr)
            self._sec_base_ptr = C.c_void_p()
        if getattr(self, "_base_ptr", None) and self._base_ptr.value:
            self._lib.spn_base_close(self._base_ptr)
            self._base_ptr = C.c_void_p()

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "Router":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _ensure_open(self) -> C.c_void_p:
        if not self._router_ptr.value:
            raise RuntimeError("Router is closed")
        return self._router_ptr

    @property
    def dim(self) -> int:
        """Embedding dimension of the loaded `.spnx` table (e.g., 256)."""
        return int(self._lib.spn_router_dim(self._ensure_open()))

    @property
    def policy(self) -> PolicyInfo:
        """Active conformal selective-triage policy thresholds and scope-gate configuration."""
        info = _CPolicyInfo()
        _check(self._lib, self._lib.spn_get_policy(self._ensure_open(), C.byref(info)), "spn_get_policy")
        return PolicyInfo._from_c(info)

    @staticmethod
    def _compose_flags(flags: int, requires_args: bool, same_type_args: bool) -> int:
        f = int(flags)
        if same_type_args:
            f |= SAME_TYPE_ARGS
        if requires_args:
            f |= REQUIRES_ARGS
        return f

    def register_tool(
        self,
        description: str = "",
        *,
        flags: int = 0,
        requires_args: bool = False,
        same_type_args: bool = False,
        converse_of: int = -1,
    ) -> tuple[int, int]:
        raw = description.encode("utf-8")
        tid = C.c_uint32()
        eid = C.c_uint64()
        fl = self._compose_flags(flags, requires_args, same_type_args)
        _check(
            self._lib,
            self._lib.spn_register_route(self._ensure_open(), raw, len(raw), fl, int(converse_of), C.byref(tid), C.byref(eid)),
            "spn_register_route",
        )
        return int(tid.value), int(eid.value)

    def register_tool_json(
        self,
        schema: str | dict[str, Any],
        *,
        flags: int = 0,
        requires_args: bool = False,
        same_type_args: bool = False,
        converse_of: int = -1,
    ) -> tuple[int, int]:
        raw = (json.dumps(schema, ensure_ascii=False) if isinstance(schema, dict) else schema).encode("utf-8")
        tid = C.c_uint32()
        eid = C.c_uint64()
        fl = self._compose_flags(flags, requires_args, same_type_args)
        _check(
            self._lib,
            self._lib.spn_register_route_json(self._ensure_open(), raw, len(raw), fl, int(converse_of), C.byref(tid), C.byref(eid)),
            "spn_register_route_json",
        )
        return int(tid.value), int(eid.value)

    def register_tools_batch(
        self,
        tools: Sequence[str | dict[str, Any]],
        *,
        flags: int | Sequence[int] = 0,
        requires_args: bool | Sequence[bool] = False,
        same_type_args: bool | Sequence[bool] = False,
        converse_of: int | Sequence[int] = -1,
        is_json: bool | Sequence[bool] | None = None,
    ) -> list[tuple[int, int]]:
        """Bulk-registers a catalog of tool descriptions or dict/JSON schemas with a single compaction & publish."""
        n = len(tools)
        if n == 0:
            return []
        texts: list[str] = []
        json_flags = (C.c_uint8 * n)()
        fl_arr = (C.c_uint32 * n)()
        conv_arr = (C.c_int32 * n)()

        fl_seq = [flags] * n if isinstance(flags, int) else list(flags)
        req_seq = [requires_args] * n if isinstance(requires_args, bool) else list(requires_args)
        same_seq = [same_type_args] * n if isinstance(same_type_args, bool) else list(same_type_args)
        conv_seq = [converse_of] * n if isinstance(converse_of, int) else list(converse_of)
        if len(fl_seq) != n or len(req_seq) != n or len(same_seq) != n or len(conv_seq) != n:
            raise ValueError("Per-tool metadata sequences must match len(tools)")

        if is_json is None:
            j_seq = [isinstance(t, dict) for t in tools]
        elif isinstance(is_json, bool):
            j_seq = [is_json] * n
        else:
            j_seq = list(is_json)
            if len(j_seq) != n:
                raise ValueError("len(is_json) must match len(tools)")

        for i, item in enumerate(tools):
            if isinstance(item, dict):
                texts.append(json.dumps(item, ensure_ascii=False))
                json_flags[i] = 1
            else:
                texts.append(str(item))
                json_flags[i] = 1 if j_seq[i] else 0
            fl_arr[i] = self._compose_flags(fl_seq[i], bool(req_seq[i]), bool(same_seq[i]))
            conv_arr[i] = int(conv_seq[i])

        blob, offs = _pack_utf8(texts)
        out_t = (C.c_uint32 * n)()
        out_e = (C.c_uint64 * n)()
        _check(
            self._lib,
            self._lib.spn_register_routes_batch(
                self._ensure_open(), blob, offs, fl_arr, conv_arr, json_flags, n, out_t, out_e,
            ),
            "spn_register_routes_batch",
        )
        return [(int(out_t[i]), int(out_e[i])) for i in range(n)]

    def remove_tool(self, tool_id: int) -> None:
        _check(self._lib, self._lib.spn_remove_route(self._ensure_open(), int(tool_id)), "spn_remove_route")

    def learn(self, text: str, tool_id: int) -> int:
        raw = text.encode("utf-8")
        eid = C.c_uint64()
        _check(self._lib, self._lib.spn_learn(self._ensure_open(), raw, len(raw), int(tool_id), C.byref(eid)), "spn_learn")
        return int(eid.value)

    def append(self, text: str, tool_id: int) -> int:
        """Appends an example without solving online; call `compact()` once after bulk appending."""
        raw = text.encode("utf-8")
        eid = C.c_uint64()
        _check(self._lib, self._lib.spn_append(self._ensure_open(), raw, len(raw), int(tool_id), C.byref(eid)), "spn_append")
        return int(eid.value)

    def unlearn(self, example_id: int) -> None:
        _check(self._lib, self._lib.spn_unlearn(self._ensure_open(), int(example_id)), "spn_unlearn")

    def compact(self, rel_tol: float = 1e-3) -> float:
        cert = C.c_double()
        _check(self._lib, self._lib.spn_compact(self._ensure_open(), float(rel_tol), C.byref(cert)), "spn_compact")
        return float(cert.value)

    def enable_lexical_shadow(
        self,
        anchors: Sequence[str] | None = None,
        *,
        lambda_weight: float = 0.35,
        beta: float = 16.0,
        top_k: int = 64,
        kappa: float = 2.0,
    ) -> None:
        """Enables zero-label Lexical Shadow Residualization (BM25 / rare-IDF minus primary anchor shadow).

        When `anchors` is omitted or empty, automatically seeds the anchor bank from registered tool & support texts.
        """
        if anchors:
            blob, offs = _pack_utf8(anchors)
            n_anc = len(anchors)
        else:
            blob, offs, n_anc = None, None, 0
        _check(
            self._lib,
            self._lib.spn_enable_lexical_shadow(
                self._ensure_open(), blob, offs, n_anc,
                float(lambda_weight), float(beta), int(top_k), float(kappa),
            ),
            "spn_enable_lexical_shadow",
        )

    def disable_lexical_shadow(self) -> None:
        _check(self._lib, self._lib.spn_disable_lexical_shadow(self._ensure_open()), "spn_disable_lexical_shadow")

    def enable_table_shadow(
        self,
        secondary_base_path: str | os.PathLike[str],
        secondary_delta_path: str | os.PathLike[str] | None = None,
        *,
        anchors: Sequence[str] | None = None,
        lambda_weight: float = 0.50,
        beta: float = 16.0,
        top_k: int = 64,
    ) -> None:
        """Enables zero-label cross-space Shadow Residualization with a secondary `.spnx` (+ optional `.spnd`) table."""
        sec_base = C.c_void_p()
        b_bytes = os.fsencode(os.fspath(secondary_base_path))
        d_bytes = os.fsencode(os.fspath(secondary_delta_path)) if secondary_delta_path is not None else None
        _check(self._lib, self._lib.spn_base_open(b_bytes, C.byref(sec_base)), "spn_base_open")
        try:
            if anchors:
                blob, offs = _pack_utf8(anchors)
                n_anc = len(anchors)
            else:
                blob, offs, n_anc = None, None, 0
            _check(
                self._lib,
                self._lib.spn_enable_table_shadow(
                    self._ensure_open(), sec_base, d_bytes, blob, offs, n_anc,
                    float(lambda_weight), float(beta), int(top_k),
                ),
                "spn_enable_table_shadow",
            )
            if getattr(self, "_sec_base_ptr", None) and self._sec_base_ptr.value:
                self._lib.spn_base_close(self._sec_base_ptr)
            self._sec_base_ptr = sec_base
        except Exception:
            if sec_base.value:
                self._lib.spn_base_close(sec_base)
            raise

    def disable_table_shadow(self) -> None:
        _check(self._lib, self._lib.spn_disable_table_shadow(self._ensure_open()), "spn_disable_table_shadow")
        if getattr(self, "_sec_base_ptr", None) and self._sec_base_ptr.value:
            self._lib.spn_base_close(self._sec_base_ptr)
            self._sec_base_ptr = C.c_void_p()

    def set_scope_gate(self, mode: str | int) -> None:
        key = mode.lower() if isinstance(mode, str) else mode
        if key not in _GATE_MAP:
            raise ValueError(f"Unknown scope_gate {mode!r}; expected 'energy', 'prototype', or 'bonferroni'")
        _check(self._lib, self._lib.spn_set_scope_gate(self._ensure_open(), int(_GATE_MAP[key])), "spn_set_scope_gate")

    def calibrate(self) -> None:
        _check(self._lib, self._lib.spn_calibrate(self._ensure_open()), "spn_calibrate")

    def _calibrate_heldout_impl(
        self,
        queries: Sequence[tuple[str, int | Sequence[int]]],
        eps_set: float,
        eps_scope: float,
        clauses_mode: int,
    ) -> None:
        n = len(queries)
        if n == 0:
            raise ValueError("queries must not be empty")
        texts: list[str] = []
        flat_gold: list[int] = []
        gold_offs = (C.c_uint32 * (n + 1))()
        gold_offs[0] = 0
        for i, (qtext, gold) in enumerate(queries):
            texts.append(qtext)
            glist = [int(gold)] if isinstance(gold, int) else [int(g) for g in gold]
            if not glist:
                raise ValueError(f"queries[{i}] has empty gold tool IDs")
            flat_gold.extend(glist)
            gold_offs[i + 1] = len(flat_gold)
        blob, text_offs = _pack_utf8(texts)
        gold_arr = (C.c_uint32 * len(flat_gold))(*flat_gold)
        _check(
            self._lib,
            self._lib.spn_calibrate_heldout(
                self._ensure_open(), blob, text_offs, gold_arr, gold_offs, n,
                float(eps_set), float(eps_scope), int(clauses_mode),
            ),
            "spn_calibrate_heldout",
        )

    def calibrate_heldout(
        self,
        queries: Sequence[tuple[str, int | Sequence[int]]],
        *,
        eps_set: float = 0.05,
        eps_scope: float = 0.01,
    ) -> None:
        """Exact split-conformal calibration of scope gate and shortlist sets on held-out `(query, gold_id_or_ids)` pairs."""
        self._calibrate_heldout_impl(queries, eps_set, eps_scope, 0)

    def calibrate_clauses_heldout(
        self,
        queries: Sequence[tuple[str, int | Sequence[int]]],
        *,
        eps_set: float = 0.05,
        eps_scope: float = 0.01,
    ) -> None:
        """Exact split-conformal calibration for `route_clauses()` on held-out multi-tool `(query, gold_ids)` pairs."""
        self._calibrate_heldout_impl(queries, eps_set, eps_scope, 1)

    def encode(self, text: str) -> EncodingResult:
        """Encodes UTF-8 text into a `dim`-dimensional unit vector with causal discourse-decay pooling."""
        rptr = self._ensure_open()
        d = int(self._lib.spn_router_dim(rptr))
        raw = text.encode("utf-8")
        z = (C.c_float * d)()
        rad = C.c_float()
        hits = C.c_uint32()
        _check(self._lib, self._lib.spn_encode(rptr, raw, len(raw), z, C.byref(rad), C.byref(hits)), "spn_encode")
        return EncodingResult(z=tuple(float(z[j]) for j in range(d)), radius=float(rad.value), hits=int(hits.value))

    def encode_batch(self, texts: Sequence[str], *, as_numpy: bool = False) -> Any:
        """Batch-encodes UTF-8 texts. When `as_numpy=True`, writes directly into `(Z [N,D], radii [N], hits [N])` NumPy arrays."""
        rptr = self._ensure_open()
        d = int(self._lib.spn_router_dim(rptr))
        n = len(texts)
        if as_numpy:
            import numpy as np  # optional fast path

            if n == 0:
                return np.zeros((0, d), dtype=np.float32), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.uint32)
            blob, offs = _pack_utf8(texts)
            z_np = np.empty((n, d), dtype=np.float32)
            r_np = np.empty(n, dtype=np.float32)
            h_np = np.empty(n, dtype=np.uint32)
            _check(
                self._lib,
                self._lib.spn_encode_batch(
                    rptr, blob, offs, n,
                    z_np.ctypes.data_as(C.POINTER(C.c_float)),
                    r_np.ctypes.data_as(C.POINTER(C.c_float)),
                    h_np.ctypes.data_as(C.POINTER(C.c_uint32)),
                ),
                "spn_encode_batch",
            )
            return z_np, r_np, h_np

        if n == 0:
            return []
        blob, offs = _pack_utf8(texts)
        z_buf = (C.c_float * (n * d))()
        r_buf = (C.c_float * n)()
        h_buf = (C.c_uint32 * n)()
        _check(self._lib, self._lib.spn_encode_batch(rptr, blob, offs, n, z_buf, r_buf, h_buf), "spn_encode_batch")
        return [
            EncodingResult(
                z=tuple(float(z_buf[i * d + j]) for j in range(d)),
                radius=float(r_buf[i]),
                hits=int(h_buf[i]),
            )
            for i in range(n)
        ]

    def route(self, text: str) -> Decision:
        raw = text.encode("utf-8")
        out = _CDecision()
        _check(self._lib, self._lib.spn_route(self._ensure_open(), raw, len(raw), C.byref(out)), "spn_route")
        return Decision._from_c(out)

    def route_batch(self, texts: Sequence[str]) -> list[Decision]:
        n = len(texts)
        if n == 0:
            return []
        blob, offs = _pack_utf8(texts)
        outs = (_CDecision * n)()
        _check(self._lib, self._lib.spn_route_batch(self._ensure_open(), blob, offs, n, outs), "spn_route_batch")
        return [Decision._from_c(outs[i]) for i in range(n)]

    def rank(self, text: str, top_k: int = 16) -> list[tuple[int, float]]:
        if top_k <= 0:
            return []
        raw = text.encode("utf-8")
        tools = (C.c_uint32 * top_k)()
        logits = (C.c_float * top_k)()
        out_n = C.c_size_t()
        _check(self._lib, self._lib.spn_rank(self._ensure_open(), raw, len(raw), tools, logits, top_k, C.byref(out_n)), "spn_rank")
        return [(int(tools[i]), float(logits[i])) for i in range(int(out_n.value))]

    def route_clauses(self, text: str, max_tools: int = 16) -> tuple[list[tuple[int, float]], bool]:
        raw = text.encode("utf-8")
        cap = max(int(max_tools), 1)
        tools = (C.c_uint32 * cap)()
        probs = (C.c_float * cap)()
        abst = C.c_int()
        out_n = C.c_size_t()
        _check(
            self._lib,
            self._lib.spn_route_clauses(self._ensure_open(), raw, len(raw), tools, probs, cap, C.byref(abst), C.byref(out_n)),
            "spn_route_clauses",
        )
        m = min(int(out_n.value), int(max_tools))
        return [(int(tools[i]), float(probs[i])) for i in range(m)], bool(abst.value)

    def record_outcome(self, decision: Decision, first_tool_was_correct: bool) -> bool:
        st = self._lib.spn_record_outcome(self._ensure_open(), C.byref(decision._raw), 1 if first_tool_was_correct else 0)
        return st == 0

    def save(self, path: str | os.PathLike[str]) -> None:
        _check(self._lib, self._lib.spn_router_save(self._ensure_open(), os.fsencode(os.fspath(path))), "spn_router_save")

    def load(self, path: str | os.PathLike[str]) -> None:
        _check(self._lib, self._lib.spn_router_load(self._ensure_open(), os.fsencode(os.fspath(path))), "spn_router_load")
