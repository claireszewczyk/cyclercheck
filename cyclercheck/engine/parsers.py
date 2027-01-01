"""File readers. Each reader returns one or more RawTable objects with the instrument's own headers.

Nothing here decides what a column means. Known instrument layouts carry a suggested mapping
(`hint`), and mapping.py turns that, the customer's saved mappings, or a proposal into canonical data.
"""
from __future__ import annotations

import csv
import io
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MAX_ROWS = 20_000_000


@dataclass
class RawTable:
    df: pd.DataFrame
    source: str                       # file name
    fmt: str                          # detected format id
    instrument: str | None = None     # e.g. "Arbin", "Maccor", "Neware", "BioLogic"
    part: str | None = None           # sheet, group or struct path inside the file
    hint: dict = field(default_factory=dict)   # suggested mapping for known layouts
    notes: list = field(default_factory=list)  # parser warnings in plain English

    @property
    def headers(self) -> list[str]:
        return [str(c) for c in self.df.columns]


class ParseError(Exception):
    """Raised with a plain-English message the customer can act on."""


# ---------------------------------------------------------------- detection
def sniff(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    with open(path, "rb") as f:
        head = f.read(4096)
    if head.startswith(b"\x89HDF\r\n\x1a\n"):
        return "hdf5"
    if head[:116].startswith(b"MATLAB 7.3"):
        return "mat73"
    if head.startswith(b"MATLAB"):
        return "mat"
    if head.startswith(b"PK\x03\x04"):
        if ext == ".ndax":
            return "neware_ndax"
        return "xlsx"
    if head.startswith(b"\xd0\xcf\x11\xe0"):
        return "xls"
    if head.startswith(b"TDSm"):
        return "tdms"
    if head.startswith(b"PAR1"):
        return "parquet"
    if head.startswith(b"BIO-LOGIC MODULAR FILE"):
        return "biologic_mpr"
    if head[4:19] == b"Standard Jet DB" or head[4:19] == b"Standard ACE DB" or ext == ".res":
        return "arbin_res"
    if ext == ".nda" or head.startswith(b"NEWARE"):
        return "neware_nda"
    text = head.decode("latin-1", errors="replace")
    if text.startswith("EC-Lab ASCII FILE") or "Nb header lines" in text[:200]:
        return "biologic_mpt"
    if ext == ".dta" and "EXPLAIN" in text[:200].upper():
        return "gamry_dta"
    if ext == ".lvm" or text.startswith("LabVIEW Measurement"):
        return "lvm"
    if ext in (".json", ".jsonl"):
        return "json"
    # Maccor raw binaries have numeric extensions (.001, .023) and are not text.
    if re.fullmatch(r"\.\d{3}", ext) and sum(c < 9 or 13 < c < 32 for c in head[:512]) > 20:
        return "maccor_raw"
    if sum(c < 9 or 13 < c < 32 for c in head[:1024]) > 40:
        return "binary_unknown"
    return "text"


# ---------------------------------------------------------------- text tables
def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16"):
        try:
            s = raw.decode(enc)
            if enc == "utf-16" and not raw.startswith((b"\xff\xfe", b"\xfe\xff")):
                continue
            return s
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def _is_num(tok: str) -> bool:
    t = tok.strip().strip('"')
    if not t:
        return False
    t = t.replace(",", ".") if t.count(",") == 1 and "." not in t else t
    try:
        float(t)
        return True
    except ValueError:
        return False


def _find_header(lines: list[str], delim: str) -> int:
    """Index of the header row: the first mostly-text row as wide as the data rows, followed by numeric rows."""
    probe = [l for l in lines[:400] if l.strip()]
    widths = [len(l.split(delim)) for l in probe[len(probe) // 3:]] or [1]
    mode = max(set(widths), key=widths.count)
    for i in range(min(len(lines) - 1, 300)):
        toks = lines[i].split(delim)
        w = len(toks)
        if w < max(2, mode - 1):
            continue
        text_share = sum(not _is_num(t) and t.strip() != "" for t in toks) / w
        nxt = [l for l in lines[i + 1:i + 6] if l.strip()]
        if text_share >= 0.5 and nxt:
            num_share = np.mean([sum(_is_num(t) for t in l.split(delim)) / max(len(l.split(delim)), 1) for l in nxt])
            if num_share >= 0.4:
                return i
    return 0


def _read_text_table(text: str, source: str, fmt: str = "text", skip: int | None = None) -> RawTable:
    lines = text.splitlines()
    if not lines:
        raise ParseError(f"{source} is empty.")
    sample = "\n".join(lines[:60] if skip is None else lines[skip:skip + 60])
    delim = None
    for d in ("\t", ";", ",", "|"):
        counts = [l.count(d) for l in sample.splitlines() if l.strip()]
        if counts and np.median(counts) >= 1 and (max(counts) - np.median(counts)) <= max(3, np.median(counts)):
            delim = d
            break
    if delim is None:
        try:
            delim = csv.Sniffer().sniff(sample).delimiter
        except csv.Error:
            delim = r"\s+"
    hdr = skip if skip is not None else (_find_header(lines, delim) if delim != r"\s+" else 0)
    body = "\n".join(lines[hdr:])
    # Decimal commas: a semicolon or tab file whose numbers use commas.
    decimal = "."
    if delim in (";", "\t"):
        probe = lines[hdr + 1:hdr + 20]
        if sum(bool(re.search(r"\d,\d", l)) for l in probe) > len(probe) / 2 and not any(re.search(r"\d\.\d", l) for l in probe):
            decimal = ","
    df = pd.read_csv(io.StringIO(body), sep=delim, decimal=decimal, engine="python" if delim == r"\s+" else "c",
                     skipinitialspace=True, nrows=MAX_ROWS, on_bad_lines="skip")
    df.columns = [str(c).strip().strip('"') for c in df.columns]
    df = df.loc[:, [c for c in df.columns if not c.startswith("Unnamed")] or df.columns]
    notes = []
    if hdr:
        notes.append(f"Skipped {hdr} metadata line(s) above the column headers.")
    if decimal == ",":
        notes.append("Numbers use a decimal comma; converted.")
    return RawTable(df=df, source=source, fmt=fmt, notes=notes)


# ---------------------------------------------------------------- known instrument layouts
def _instrument_hint(t: RawTable) -> None:
    """Recognise vendor layouts from their exact headers and attach a suggested mapping."""
    h = set(t.headers)
    low = {c.lower(): c for c in t.headers}
    # Arbin MITS / MITS Pro export
    if {"Test_Time(s)", "Voltage(V)", "Current(A)"} <= h or {"Test Time (s)", "Voltage (V)", "Current (A)"} <= h:
        t.instrument = "Arbin"
        t.hint = {"sign": "positive_is_charge"}
    # Maccor text export: unsigned Amps plus State column (C charge, D discharge, R rest)
    elif ("Amps" in h or "Current" in h) and ("State" in h or "Md" in h) and ("Volts" in h or "Voltage" in h) and any(k in low for k in ("rec#", "cyc#", "cycle p", "test (sec)", "test time")):
        t.instrument = "Maccor"
        state = "State" if "State" in h else "Md"
        t.hint = {"sign": {"from_column": state, "discharge_values": ["D"], "charge_values": ["C"], "unsigned": True}}
    # Neware export
    elif any(c in h for c in ("Current(mA)", "Current(A)")) and any(c in h for c in ("Step Type", "Step_Type", "Status")) and any("Cycle" in c for c in h):
        t.instrument = "Neware"
        t.hint = {"sign": "positive_is_charge"}
    # BioLogic text
    elif "Ewe/V" in h or "Ecell/V" in h:
        t.instrument = "BioLogic"
        t.hint = {"sign": "positive_is_charge"}


# ---------------------------------------------------------------- readers per format
def _read_excel(path: str, source: str, fmt: str) -> list[RawTable]:
    engine = "xlrd" if fmt == "xls" else "openpyxl"
    xl = pd.ExcelFile(path, engine=engine)
    tables = []
    for sh in xl.sheet_names:
        peek = xl.parse(sh, header=None, nrows=60)
        if peek.empty or peek.shape[1] < 2:
            continue
        lines = ["\x1f".join("" if pd.isna(v) else str(v) for v in row) for row in peek.itertuples(index=False)]
        hdr = _find_header(lines, "\x1f")
        df = xl.parse(sh, header=hdr)
        df = df.dropna(axis=1, how="all")
        df.columns = [str(c).strip() for c in df.columns]
        num = df.select_dtypes("number")
        if len(df) < 3 or num.shape[1] < 2:
            continue
        tables.append(RawTable(df=df, source=source, fmt=fmt, part=sh, notes=[f"Read sheet '{sh}'."]))
    # Arbin and Neware split long tests over several sheets with identical headers: join them.
    merged: dict[tuple, RawTable] = {}
    for t in tables:
        key = tuple(t.headers)
        if key in merged:
            merged[key].df = pd.concat([merged[key].df, t.df], ignore_index=True)
            merged[key].notes.append(f"Joined sheet '{t.part}' (same columns).")
        else:
            merged[key] = t
    if not merged:
        raise ParseError(f"{source}: no sheet with a numeric data table was found.")
    return list(merged.values())


def _flatten_h5(path: str, source: str) -> list[RawTable]:
    import h5py
    out = []
    try:  # pandas HDFStore tables first
        with pd.HDFStore(path, mode="r") as st:
            for k in st.keys():
                obj = st.get(k)
                if isinstance(obj, pd.DataFrame) and len(obj):
                    out.append(RawTable(df=obj.reset_index(drop=False) if obj.index.name else obj, source=source, fmt="hdf5", part=k))
        if out:
            return out
    except Exception:
        pass
    groups: dict[str, dict] = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            if obj.dtype.names:  # compound table
                out.append(RawTable(df=pd.DataFrame(obj[()]), source=source, fmt="hdf5", part=name))
            elif obj.ndim == 1 and obj.shape[0] > 2 and obj.dtype.kind in "fiub":
                parent = name.rsplit("/", 1)[0] if "/" in name else "/"
                groups.setdefault(parent, {})[name.rsplit("/", 1)[-1]] = obj[()]
            elif obj.ndim == 2 and min(obj.shape) <= 64 and max(obj.shape) > 2 and obj.dtype.kind in "fiu":
                a = obj[()]
                a = a.T if a.shape[0] < a.shape[1] else a
                cols = obj.attrs.get("columns") or obj.attrs.get("column_names")
                cols = [c.decode() if isinstance(c, bytes) else str(c) for c in cols] if cols is not None and len(cols) == a.shape[1] else [f"{name}[{i}]" for i in range(a.shape[1])]
                out.append(RawTable(df=pd.DataFrame(a, columns=cols), source=source, fmt="hdf5", part=name))

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    for parent, cols in groups.items():
        by_len: dict[int, dict] = {}
        for k, v in cols.items():
            by_len.setdefault(len(v), {})[k] = v
        for n, c in by_len.items():
            if len(c) >= 2:
                out.append(RawTable(df=pd.DataFrame(c), source=source, fmt="hdf5", part=parent))
    if not out:
        raise ParseError(f"{source}: the HDF5 file has no 1-D channels or tables we could line up.")
    return out


def _flatten_mat(path: str, source: str, v73: bool) -> list[RawTable]:
    if v73:
        return _flatten_h5(path, source)
    import scipy.io
    m = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    out = []

    def walk(obj, prefix, depth=0):
        if depth > 6 or len(out) > 5000:
            return
        if hasattr(obj, "_fieldnames"):
            cols = {}
            for k in obj._fieldnames:
                v = getattr(obj, k)
                if isinstance(v, np.ndarray) and v.ndim == 1 and v.size > 2 and v.dtype.kind in "fiu":
                    cols[k] = v
                else:
                    walk(v, f"{prefix}.{k}", depth + 1)
            by_len: dict[int, dict] = {}
            for k, v in cols.items():
                by_len.setdefault(len(v), {})[k] = v
            for n, c in by_len.items():
                if len(c) >= 2:
                    out.append(RawTable(df=pd.DataFrame(c), source=source, fmt="mat", part=prefix))
        elif isinstance(obj, np.ndarray) and obj.dtype == object:
            for idx, el in np.ndenumerate(obj):
                walk(el, f"{prefix}[{','.join(map(str, idx))}]", depth + 1)
        elif isinstance(obj, np.ndarray) and obj.ndim == 2 and obj.dtype.kind in "fiu" and min(obj.shape) <= 64 and max(obj.shape) > 2:
            a = obj.T if obj.shape[0] < obj.shape[1] else obj
            out.append(RawTable(df=pd.DataFrame(a, columns=[f"{prefix}[{i}]" for i in range(a.shape[1])]), source=source, fmt="mat", part=prefix))

    for k, v in m.items():
        if not k.startswith("__"):
            walk(v, k)
    if not out:
        raise ParseError(f"{source}: the MATLAB file has no numeric channels of equal length.")
    return out


def _read_mpr(path: str, source: str) -> list[RawTable]:
    try:
        from galvani import BioLogic  # GPLv3: used server-side only, never shipped to customers
    except ImportError as e:
        raise ParseError("BioLogic .mpr support needs the galvani package.") from e
    mpr = BioLogic.MPRfile(path)
    df = pd.DataFrame(mpr.data)
    t = RawTable(df=df, source=source, fmt="biologic_mpr", instrument="BioLogic", hint={"sign": "positive_is_charge"})
    return [t]


def _read_nda(path: str, source: str) -> list[RawTable]:
    try:
        import NewareNDA  # BSD-3-Clause
    except ImportError as e:
        raise ParseError("Neware .nda/.ndax support needs the NewareNDA package.") from e
    df = NewareNDA.read(path)
    return [RawTable(df=df, source=source, fmt="neware_nda", instrument="Neware", hint={"sign": "positive_is_charge"})]


def _read_res(path: str, source: str) -> list[RawTable]:
    """Arbin .res is a Microsoft Access (Jet) database. Read with mdbtools if installed, else access_parser."""
    import shutil
    import subprocess
    if shutil.which("mdb-export"):
        tables = subprocess.run(["mdb-tables", "-1", path], capture_output=True, text=True, check=True, timeout=300).stdout.split()
        want = [t for t in tables if t in ("Channel_Normal_Table", "Auxiliary_Table", "Global_Table")]
        out = []
        for tb in want:
            csv_text = subprocess.run(["mdb-export", path, tb], capture_output=True, text=True, check=True, timeout=300).stdout
            out.append(RawTable(df=pd.read_csv(io.StringIO(csv_text)), source=source, fmt="arbin_res", instrument="Arbin", part=tb))
    else:
        try:
            from access_parser import AccessParser  # Apache-2.0
        except ImportError as e:
            raise ParseError("Arbin .res files need mdbtools or the access_parser package on the server. "
                             "Meanwhile, an Excel or CSV export from MITS works.") from e
        db = AccessParser(path)
        out = []
        for tb in ("Channel_Normal_Table", "Auxiliary_Table", "Global_Table"):
            try:
                out.append(RawTable(df=pd.DataFrame(db.parse_table(tb)), source=source, fmt="arbin_res", instrument="Arbin", part=tb))
            except Exception:
                continue
    main = [t for t in out if t.part == "Channel_Normal_Table"]
    if not main:
        raise ParseError(f"{source}: no Channel_Normal_Table in this Arbin file.")
    m = main[0]
    m.hint = {"sign": "positive_is_charge"}
    aux = [t for t in out if t.part == "Auxiliary_Table"]
    if aux and "Data_Point" in m.df and "Data_Point" in aux[0].df and "X" in aux[0].df:
        a = aux[0].df.pivot_table(index="Data_Point", columns="AuxIndex" if "AuxIndex" in aux[0].df else None, values="X")
        a.columns = [f"Aux_Temperature(C)_{c}" for c in a.columns] if hasattr(a, "columns") else ["Aux_Temperature(C)"]
        m.df = m.df.merge(a, left_on="Data_Point", right_index=True, how="left")
        m.notes.append("Joined auxiliary channels (usually thermocouples) by data point.")
    return [m]


def _read_tdms(path: str, source: str) -> list[RawTable]:
    from nptdms import TdmsFile  # LGPL-3.0, used as a library
    f = TdmsFile.read(path)
    out = []
    for g in f.groups():
        chans = {c.name: c[:] for c in g.channels() if c[:].dtype.kind in "fiuM" and len(c) > 2}
        by_len: dict[int, dict] = {}
        for k, v in chans.items():
            by_len.setdefault(len(v), {})[k] = v
        for n, c in by_len.items():
            if len(c) >= 1:
                df = pd.DataFrame(c)
                ch0 = g.channels()[0]
                inc = ch0.properties.get("wf_increment")
                if inc and "time" not in " ".join(df.columns).lower():
                    df.insert(0, "Time (s)", np.arange(n) * float(inc))
                out.append(RawTable(df=df, source=source, fmt="tdms", part=g.name))
    if not out:
        raise ParseError(f"{source}: no numeric channels in this TDMS file.")
    return out


def _read_lvm(text: str, source: str) -> list[RawTable]:
    # LabVIEW measurement files: data after the last "***End_of_Header***"
    parts = text.split("***End_of_Header***")
    body = parts[-1].lstrip("\r\n\t")
    t = _read_text_table(body, source, fmt="lvm")
    t.notes.append("Read the data block after the LabVIEW header.")
    return [t]


def _read_mpt(text: str, source: str) -> list[RawTable]:
    m = re.search(r"Nb header lines\s*:\s*(\d+)", text[:2000])
    skip = int(m.group(1)) - 1 if m else None
    t = _read_text_table(text, source, fmt="biologic_mpt", skip=skip)
    t.instrument = "BioLogic"
    return [t]


def read_any(path: str, source: str | None = None) -> list[RawTable]:
    """Parse a file of any supported kind. Raises ParseError with a customer-facing message."""
    source = source or os.path.basename(path)
    fmt = sniff(path)
    if os.path.getsize(path) == 0:
        raise ParseError(f"{source} is empty.")
    try:
        if fmt in ("xlsx", "xls"):
            tables = _read_excel(path, source, fmt)
        elif fmt == "hdf5":
            tables = _flatten_h5(path, source)
        elif fmt in ("mat", "mat73"):
            tables = _flatten_mat(path, source, fmt == "mat73")
        elif fmt == "biologic_mpr":
            tables = _read_mpr(path, source)
        elif fmt in ("neware_nda", "neware_ndax"):
            tables = _read_nda(path, source)
        elif fmt == "arbin_res":
            tables = _read_res(path, source)
        elif fmt == "tdms":
            tables = _read_tdms(path, source)
        elif fmt == "parquet":
            tables = [RawTable(df=pd.read_parquet(path), source=source, fmt="parquet")]
        elif fmt == "json":
            tables = [RawTable(df=pd.read_json(path, lines=path.endswith(".jsonl")), source=source, fmt="json")]
        elif fmt == "maccor_raw":
            raise ParseError(f"{source} looks like a raw Maccor binary. Please export it as text from Maccor (File > Export, tab-delimited) "
                             "and upload that. We'll add direct support for this file type when a customer needs it.")
        elif fmt == "binary_unknown":
            raise ParseError(f"{source} is a binary file we don't recognise. Upload a CSV or Excel export, or tell us which instrument made it.")
        else:
            with open(path, "rb") as f:
                text = _decode(f.read())
            if fmt == "biologic_mpt":
                tables = _read_mpt(text, source)
            elif fmt == "lvm":
                tables = _read_lvm(text, source)
            else:
                tables = [_read_text_table(text, source)]
    except ParseError:
        raise
    except Exception as e:  # never leak a stack trace to a customer
        raise ParseError(f"{source} couldn't be read as {fmt}: {type(e).__name__}. We'll take a look by hand.") from e
    for t in tables:
        t.df = t.df.loc[:, ~t.df.columns.duplicated()]
        if not t.instrument:
            _instrument_hint(t)
        elif not t.hint:
            _instrument_hint(t)
    return tables
