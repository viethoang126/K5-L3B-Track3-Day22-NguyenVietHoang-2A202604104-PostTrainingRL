import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.objective_variants import dr_grpo_aggregate, token_weights

pytestmark = pytest.mark.stretch

# Ví dụ tính tay: hai completion, token loss [-1] (độ dài 1) và [1, 1, 1] (độ dài 3), mask toàn 1.
TOKENS = [[-1], [1, 1, 1]]
MASK = [[1], [1, 1, 1]]


def test_hand_example_three_aggregations():
    # GRPO: (-1 + 3/3) / 2 = 0,0.  DAPO: (-1 + 3) / 4 = 0,5.  Dr. GRPO, max_len = 4: (-1 + 3) / (2 * 4) = 0,25.
    assert aggregate_loss(TOKENS, MASK, "grpo") == 0.0
    assert aggregate_loss(TOKENS, MASK, "dapo") == 0.5
    assert dr_grpo_aggregate(TOKENS, MASK, 4) == 0.25


def test_token_weights_by_hand():
    # Độ dài (1, 3): GRPO cho token ngắn trọng số 1/2 và token dài 1/6;
    # DAPO cho mọi token 1/4; Dr. GRPO cho mọi token 1/(2 x 4) = 1/8.
    assert token_weights([1, 3], "grpo") == pytest.approx([1 / 2, 1 / 6])
    assert token_weights([1, 3], "dapo") == pytest.approx([1 / 4, 1 / 4])
    assert token_weights([1, 3], "dr_grpo", max_len=4) == pytest.approx([1 / 8, 1 / 8])


def test_weights_match_aggregate_functions():
    # Đặt loss 1 ở đúng một token rồi đọc ra trọng số của token đó.
    def single(row, column, fn):
        per = [[0] * len(r) for r in MASK]
        per[row][column] = 1
        return fn(per, MASK)

    grpo = lambda per, mask: aggregate_loss(per, mask, "grpo")
    dapo = lambda per, mask: aggregate_loss(per, mask, "dapo")
    dr = lambda per, mask: dr_grpo_aggregate(per, mask, 4)
    assert single(0, 0, grpo) == pytest.approx(1 / 2) and single(1, 0, grpo) == pytest.approx(1 / 6)
    assert single(0, 0, dapo) == single(1, 2, dapo) == pytest.approx(1 / 4)
    assert single(0, 0, dr) == single(1, 2, dr) == pytest.approx(1 / 8)


def test_dr_grpo_independent_of_completion_length_normalisation():
    # Thêm token mask=0 không đổi gì; completion rỗng vẫn tính vào số completion ở mẫu số.
    assert dr_grpo_aggregate([[1, 5], [2]], [[1, 0], [1]], 4) == pytest.approx((1 + 2) / (2 * 4))
    assert dr_grpo_aggregate([[3], []], [[1], []], 4) == pytest.approx(3 / 8)
    assert dr_grpo_aggregate([], [], 4) == 0.0


def test_dr_grpo_bad_arguments():
    for bad in (0, -1, True, 2.0):
        with pytest.raises(ValueError):
            dr_grpo_aggregate(TOKENS, MASK, bad)
    with pytest.raises(ValueError):
        dr_grpo_aggregate([[1]], [[2]], 4)


def test_dr_grpo_advantage_has_no_std_scaling():
    # [1, 0, 0, 1]: trung bình 0,5 nên advantage Dr. GRPO là ±0,5, còn GRPO chia std mẫu √(1/3):
    # 0,5 / (0,5774 + 1e-4) = 0,8659.
    dr, _ = group_advantages([1, 0, 0, 1], 4, scale="none")
    grpo, _ = group_advantages([1, 0, 0, 1], 4)
    assert dr == [0.5, -0.5, -0.5, 0.5]
    assert grpo[0] == pytest.approx(0.865875430, abs=1e-6)
