"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_name(value) -> bool:
    return isinstance(value, str) and bool(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    for data in (a, b, families):
        if not isinstance(data, dict):
            raise ValueError("a, b, families phải là dict.")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("a, b, families phải có cùng tập ID và không rỗng.")
    if any(not _is_name(i) for i in a):
        raise ValueError("ID phải là str khác rỗng.")
    if any(not _is_number(v) for v in a.values()) or any(not _is_number(v) for v in b.values()):
        raise ValueError("a và b phải chứa số hữu hạn.")
    if any(not _is_name(f) for f in families.values()):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if not _is_int(iters) or iters <= 0 or not _is_int(seed):
        raise ValueError("iters phải là int dương, seed là int.")
    by_family: dict[str, list[float]] = {}
    for task_id in sorted(a):
        by_family.setdefault(families[task_id], []).append(a[task_id] - b[task_id])
    groups = [by_family[name] for name in sorted(by_family)]
    total = sum(len(group) for group in groups)
    point = sum(sum(group) for group in groups) / total
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        acc = 0.0
        for group in groups:
            m = len(group)
            for _ in range(m):
                acc += group[rng.randrange(m)]
        means.append(acc / total)
    means.sort()
    lo = means[max(0, math.ceil(0.025 * iters) - 1)]
    hi = means[min(iters - 1, math.ceil(0.975 * iters) - 1)]
    return (point, lo, hi)


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}
    pairs: dict[tuple[str, str], list[dict]] = {}
    family_of: dict[tuple[str, str], str] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key in ("checkpoint", "family", "id"):
            if not _is_name(row.get(key)):
                raise ValueError(f"{key} phải là str khác rỗng.")
        for key in ("greedy", "formatted", "truncated"):
            if not isinstance(row.get(key), bool):
                raise ValueError(f"{key} phải là bool.")
        if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_int(row.get("length")) or row["length"] < 0:
            raise ValueError("length phải là int không âm.")
        key = (row["checkpoint"], row["id"])
        if family_of.setdefault(key, row["family"]) != row["family"]:
            raise ValueError("Một cặp checkpoint và id chỉ có một họ.")
        pairs.setdefault(key, []).append(row)
    min_samples = None
    for group in pairs.values():
        if len({r["sample_idx"] for r in group}) != len(group):
            raise ValueError("Trùng sample_idx trong cặp checkpoint và id.")
        if sum(r["greedy"] for r in group) != 1:
            raise ValueError("Mỗi cặp cần đúng một dòng greedy.")
        normal = sum(not r["greedy"] for r in group)
        if normal < 1:
            raise ValueError("Mỗi cặp cần ít nhất một mẫu thường.")
        min_samples = normal if min_samples is None else min(min_samples, normal)
    k_list = list(k_list)
    if (any(not _is_int(k) or k <= 0 for k in k_list) or len(set(k_list)) != len(k_list)
            or any(k > min_samples for k in k_list)):
        raise ValueError("k_list phải gồm int dương duy nhất và k <= số mẫu thường.")

    def stats(groups: list[list[dict]]) -> dict:
        flat = [r for group in groups for r in group]
        result = {}
        for k in k_list:
            values = []
            for group in groups:
                normal = [r for r in group if not r["greedy"]]
                values.append(pass_at_k(len(normal), sum(r["correct"] for r in normal), k))
            result[f"pass_at_{k}"] = sum(values) / len(values)
        greedy = [r["correct"] for r in flat if r["greedy"]]
        result["greedy_accuracy"] = sum(greedy) / len(greedy)
        result["format_rate"] = sum(r["formatted"] for r in flat) / len(flat)
        result["truncation_rate"] = sum(r["truncated"] for r in flat) / len(flat)
        result["mean_length"] = sum(r["length"] for r in flat) / len(flat)
        return result

    summary = {}
    for checkpoint in sorted({key[0] for key in pairs}):
        keys = sorted(key for key in pairs if key[0] == checkpoint)
        entry = stats([pairs[key] for key in keys])
        entry["by_family"] = {
            family: stats([pairs[key] for key in keys if family_of[key] == family])
            for family in sorted({family_of[key] for key in keys})
        }
        summary[checkpoint] = entry
    return summary
