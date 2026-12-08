import pytest

from submission.stretch.json_verifier import parse_net_quantity, verify_json

pytestmark = pytest.mark.stretch


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 12}', "12"),
    ('  {"net_quantity": -25}\n', "-25"),
    ('{"net_quantity": 0}', "0"),
    ('{\n  "net_quantity": 135\n}', "135"),
])
def test_valid_outputs_pass(text, answer):
    assert verify_json(text, answer) == 1.0


def test_duplicate_keys_rejected():
    # json.loads thường lấy giá trị cuối: {"net_quantity": 9, "net_quantity": 12} ra 12.
    text = '{"net_quantity": 9, "net_quantity": 12}'
    assert verify_json(text, "12") == 0.0
    assert verify_json('{"net_quantity": 12, "net_quantity": 12}', "12") == 0.0, "Trùng cùng giá trị vẫn sai."


def test_duplicate_keys_rejected_when_nested():
    assert verify_json('{"net_quantity": 12, "x": {"a": 1, "a": 2}}', "12") == 0.0
    assert parse_net_quantity('{"x": {"a": 1, "a": 2}}') is None


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
])
def test_bool_rejected_even_though_python_equals_int(text, answer):
    assert True == 1 and False == 0  # lý do cần chặn riêng
    assert verify_json(text, answer) == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 13}',          # sai giá trị
    '{"net_quantity": "12"}',        # chuỗi
    '{"net_quantity": 12.0}',        # số thực
    '{"net_quantity": 1.2e1}',       # ký hiệu khoa học
    '{"net_quantity": 012}',         # số 0 đầu (cũng không phải JSON hợp lệ)
    '{"net_quantity": -0}',          # -0
    '{"net_quantity": NaN}',
    '{"net_quantity": Infinity}',
    '{"net_quantity": null}',
    '{"net_quantity": [12]}',
    '{"net_quantity": 12, "note": "x"}',   # khóa thừa
    '{"quantity": 12}',                    # sai tên khóa
    'Kết quả: {"net_quantity": 12}',       # văn bản ngoài JSON
    '{"net_quantity": 12} xong',
    '```json\n{"net_quantity": 12}\n```',
    '[{"net_quantity": 12}]',
    '12',
    '',
    '{"net_quantity": 12',                 # JSON bị cụt
])
def test_wrong_or_malformed_rejected(text):
    assert verify_json(text, "12") == 0.0


def test_truncated_and_bad_arguments():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json('{"net_quantity": 12}', 12) == 0.0
    assert verify_json(None, "12") == 0.0
    assert verify_json('{"net_quantity": 12}', "12", truncated=1) == 0.0


def test_deep_nesting_does_not_crash():
    assert verify_json("[" * 100000, "12") == 0.0
