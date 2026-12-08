"""S3: verifier cho đầu ra JSON có trường `net_quantity`.

Hợp đồng: toàn bộ completion (bỏ whitespace hai đầu) là MỘT đối tượng JSON
đúng một khóa `net_quantity`, giá trị là số nguyên chuẩn (0 hoặc -?[1-9][0-9]*)
khớp `answer`. Điểm 1.0 nếu đúng, 0.0 nếu còn lại.

Các cách khai thác bị chặn:
- khóa trùng ở mọi mức lồng nhau, ví dụ {"net_quantity": 9, "net_quantity": 12}:
  json.loads mặc định lấy giá trị cuối và lặng lẽ nuốt khóa trước;
- bool: Python coi True == 1 và isinstance(True, int), nên {"net_quantity": true}
  sẽ "đúng" với đáp án 1 nếu chỉ so bằng;
- số thực (12.0, 1e1), NaN, Infinity, -0, số 0 đầu, chuỗi "12";
- khóa thừa, văn bản ngoài JSON, mảng hoặc giá trị gốc không phải object.
"""

import json
import re

FIELD = "net_quantity"
_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")


class _Reject(ValueError):
    pass


def _no_duplicate_keys(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("khóa trùng")
    return dict(pairs)


def _parse_int(token):
    if _CANONICAL_INT.fullmatch(token) is None:
        raise _Reject("số nguyên không chuẩn")
    return int(token)


def _reject_constant(token):
    raise _Reject(f"hằng không hợp lệ: {token}")


def _reject_float(token):
    raise _Reject("số thực")


def parse_net_quantity(text):
    """Trả int hoặc None nếu text vi phạm hợp đồng JSON."""
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(text.strip(), object_pairs_hook=_no_duplicate_keys,
                          parse_int=_parse_int, parse_float=_reject_float,
                          parse_constant=_reject_constant)
    except (ValueError, RecursionError):  # _Reject và JSONDecodeError đều là ValueError
        return None
    if not isinstance(data, dict) or set(data) != {FIELD}:
        return None
    value = data[FIELD]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_json(text, answer, truncated=False):
    """Chấm 1.0 khi JSON hợp lệ, không bị cắt và net_quantity khớp answer."""
    if (not isinstance(answer, str) or _CANONICAL_INT.fullmatch(answer) is None
            or not isinstance(truncated, bool) or truncated):
        return 0.0
    value = parse_net_quantity(text)
    return 1.0 if value is not None and str(value) == answer else 0.0
