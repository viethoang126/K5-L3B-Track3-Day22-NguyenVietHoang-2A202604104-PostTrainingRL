"""S4: biến thể objective Dr. GRPO, so với GRPO và DAPO bằng ví dụ tính tay.

Dr. GRPO (Liu và cs., "Understanding R1-Zero-Like Training") bỏ hai chỗ thiên lệch của GRPO:
1. không chia advantage cho std của nhóm: A_i = r_i - mean(r), tức
   `group_advantages(..., scale="none")` của rlvr/objectives.py;
2. không chia loss theo độ dài từng completion: tổng token loss chia cho hằng số
   (số completion x max_len), nên mọi token có cùng trọng số 1/(B x max_len).
"""

from rlvr.objectives import aggregate_loss


def dr_grpo_aggregate(per_token, mask, max_len):
    """Trả loss Dr. GRPO = tổng loss token mask=1 / (số completion x max_len)."""
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    aggregate_loss(per_token, mask, "dapo")  # tái dùng để kiểm hình dạng và miền, bỏ kết quả
    if not per_token:
        return 0.0
    total = sum(x for losses, flags in zip(per_token, mask) for x, m in zip(losses, flags) if m == 1)
    return float(total / (len(per_token) * max_len))


def token_weights(lengths, loss_type, max_len=None):
    """Trọng số của một token trong completion có độ dài L, cho từng completion (mask toàn 1)."""
    n = len(lengths)
    if loss_type == "grpo":
        return [1 / (n * length) for length in lengths]
    if loss_type == "dapo":
        return [1 / sum(lengths)] * n
    if loss_type == "dr_grpo":
        return [1 / (n * max_len)] * n
    raise ValueError("loss_type phải là grpo, dapo hoặc dr_grpo.")
