#!/usr/bin/env python3
"""Minimal pure-Python Google pprof protobuf (.pb.gz) writer."""

import gzip
import os
import time
from typing import Dict, List, Optional, Tuple


def _encode_varint(value: int) -> bytes:
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _field_varint(field_num: int, value: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(value)


def _field_bytes(field_num: int, data: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(data)) + data


def _field_string(field_num: int, text: str) -> bytes:
    return _field_bytes(field_num, text.encode("utf-8"))


class PprofBuilder:
    """Builds a valid perftools.profiles.Profile protobuf and serializes to .pb.gz."""

    def __init__(
        self,
        sample_types: List[Tuple[str, str]],
        period_type: Tuple[str, str] = ("cycles", "count"),
        period: int = 1,
        default_sample_type: int = 0,
        comments: Optional[List[str]] = None,
    ) -> None:
        self._strings: List[str] = [""]
        self._str_index: Dict[str, int] = {"": 0}
        self._functions: Dict[Tuple[str, str, str, int], int] = {}
        self._function_msgs: List[bytes] = []
        self._locations: Dict[Tuple[int, int, int, int], int] = {}
        self._location_msgs: List[bytes] = []
        self._mappings: List[bytes] = []
        self._samples: List[bytes] = []

        self.sample_types = sample_types
        self.period_type = period_type
        self.period = period
        self.default_sample_type = default_sample_type
        self.comments = comments or []

        # Create one default Mapping (id=1) so tools like `go tool pprof -raw`
        # and web UI always see consistent module metadata.
        self.add_mapping(
            mapping_id=1,
            memory_start=0x1000,
            memory_limit=0xFFFFFFFF,
            file_offset=0,
            filename="computeHPWL.ptx",
            build_id="flashgpusim-sm7_qv100",
        )

    def intern(self, text: str) -> int:
        if text not in self._str_index:
            self._str_index[text] = len(self._strings)
            self._strings.append(text)
        return self._str_index[text]

    def add_mapping(
        self,
        mapping_id: int,
        memory_start: int,
        memory_limit: int,
        file_offset: int,
        filename: str,
        build_id: str = "",
    ) -> None:
        msg = bytearray()
        msg += _field_varint(1, mapping_id)
        msg += _field_varint(2, memory_start)
        msg += _field_varint(3, memory_limit)
        msg += _field_varint(4, file_offset)
        msg += _field_varint(5, self.intern(filename))
        if build_id:
            msg += _field_varint(6, self.intern(build_id))
        msg += _field_varint(7, 1)  # has_functions
        msg += _field_varint(8, 1)  # has_filenames
        msg += _field_varint(9, 1)  # has_line_numbers
        self._mappings.append(bytes(msg))

    def intern_function(
        self,
        name: str,
        system_name: Optional[str] = None,
        filename: str = "hpwl_harness.cu",
        start_line: int = 0,
    ) -> int:
        sys_n = system_name if system_name is not None else name
        key = (name, sys_n, filename, start_line)
        if key in self._functions:
            return self._functions[key]
        func_id = len(self._function_msgs) + 1
        self._functions[key] = func_id
        msg = bytearray()
        msg += _field_varint(1, func_id)
        msg += _field_varint(2, self.intern(name))
        msg += _field_varint(3, self.intern(sys_n))
        msg += _field_varint(4, self.intern(filename))
        if start_line > 0:
            msg += _field_varint(5, start_line)
        self._function_msgs.append(bytes(msg))
        return func_id

    def intern_location(
        self,
        func_name: str,
        address: int = 0,
        line_num: int = 0,
        filename: str = "hpwl_harness.cu",
        mapping_id: int = 1,
    ) -> int:
        func_id = self.intern_function(func_name, filename=filename)
        key = (func_id, int(address), int(line_num), int(mapping_id))
        if key in self._locations:
            return self._locations[key]
        loc_id = len(self._location_msgs) + 1
        self._locations[key] = loc_id
        line_msg = _field_varint(1, func_id) + (
            _field_varint(2, line_num) if line_num > 0 else b""
        )
        msg = bytearray()
        msg += _field_varint(1, loc_id)
        if mapping_id > 0:
            msg += _field_varint(2, mapping_id)
        if address > 0:
            msg += _field_varint(3, address)
        msg += _field_bytes(4, line_msg)
        self._location_msgs.append(bytes(msg))
        return loc_id

    def add_sample(
        self,
        location_ids_leaf_to_root: List[int],
        values: List[int],
        str_labels: Optional[Dict[str, str]] = None,
        num_labels: Optional[Dict[str, Tuple[int, str]]] = None,
    ) -> None:
        if len(values) != len(self.sample_types):
            raise ValueError(
                f"Expected {len(self.sample_types)} values, got {len(values)}"
            )
        msg = bytearray()
        for loc_id in location_ids_leaf_to_root:
            msg += _field_varint(1, loc_id)
        for val in values:
            msg += _field_varint(2, int(val))
        if str_labels:
            for k, v in str_labels.items():
                lbl = _field_varint(1, self.intern(k)) + _field_varint(2, self.intern(v))
                msg += _field_bytes(3, lbl)
        if num_labels:
            for k, (num, unit) in num_labels.items():
                lbl = _field_varint(1, self.intern(k)) + _field_varint(3, int(num))
                if unit:
                    lbl += _field_varint(4, self.intern(unit))
                msg += _field_bytes(3, lbl)
        self._samples.append(bytes(msg))

    def _encode_value_type(self, type_name: str, unit_name: str) -> bytes:
        return _field_varint(1, self.intern(type_name)) + _field_varint(
            2, self.intern(unit_name)
        )

    def serialize_pb(self, duration_nanos: int = 0) -> bytes:
        # Intern all header strings before emitting string_table (field 6).
        st_msgs = [self._encode_value_type(t, u) for t, u in self.sample_types]
        pt_msg = self._encode_value_type(self.period_type[0], self.period_type[1])
        comment_ids = [self.intern(c) for c in self.comments]

        default_type_idx = 0
        if 0 <= self.default_sample_type < len(self.sample_types):
            default_type_idx = self.intern(self.sample_types[self.default_sample_type][0])

        out = bytearray()
        for m in st_msgs:
            out += _field_bytes(1, m)
        for s in self._samples:
            out += _field_bytes(2, s)
        for mp in self._mappings:
            out += _field_bytes(3, mp)
        for loc in self._location_msgs:
            out += _field_bytes(4, loc)
        for fn in self._function_msgs:
            out += _field_bytes(5, fn)
        for s in self._strings:
            out += _field_string(6, s)
        out += _field_varint(9, int(time.time() * 1e9))
        if duration_nanos > 0:
            out += _field_varint(10, int(duration_nanos))
        out += _field_bytes(11, pt_msg)
        out += _field_varint(12, int(self.period))
        for cid in comment_ids:
            out += _field_varint(13, cid)
        if default_type_idx > 0:
            out += _field_varint(14, default_type_idx)
        return bytes(out)

    def write_pb_gz(self, path: str, duration_nanos: int = 0) -> int:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        raw = self.serialize_pb(duration_nanos=duration_nanos)
        with gzip.open(path, "wb") as gz:
            gz.write(raw)
        return os.path.getsize(path)
