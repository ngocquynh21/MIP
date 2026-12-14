from pathlib import Path  # Xử lý đường dẫn file/thư mục đa nền tảng (Windows/Linux/macOS)
import numpy as np  # Tính toán mảng số và thao tác vector/chỉ số nhanh
import pandas as pd  # Đọc và xử lý dữ liệu dạng bảng (DataFrame)
from scipy.optimize import Bounds, LinearConstraint, milp  # Bộ giải bài toán quy hoạch nguyên hỗn hợp (MIP)
from scipy.sparse import csr_matrix  # Tạo ma trận thưa (CSR) để đưa ràng buộc vào milp tiết kiệm bộ nhớ


def solve_offer_mip(data_dir: Path) -> tuple[pd.DataFrame, dict]:
    # Đọc 3 bảng dữ liệu đầu vào từ thư mục data_dir
    customers = pd.read_csv(data_dir / "customers.csv")
    offers = pd.read_csv(data_dir / "offers.csv")
    candidates = pd.read_csv(data_dir / "customer_offer_candidates.csv")

    # Chỉ giữ các cặp (khách hàng, offer) hợp lệ (eligible_flag == 1) làm biến quyết định x_{i,j}
    # .copy() tránh SettingWithCopyWarning; reset_index(drop=True) đánh lại chỉ số 0..n_vars-1
    feas = candidates[candidates["eligible_flag"] == 1].copy().reset_index(drop=True)
    n_vars = len(feas)  # Tổng số biến quyết định nhị phân x_{i,j} cần tối ưu

    # Lấy danh sách ID gốc để ánh xạ sang chỉ số hàng/cột (0-based) khi xây ma trận
    cust_ids = customers["customer_id"].tolist()
    offer_ids = offers["offer_id"].tolist()
    cust_to_idx = {cid: idx for idx, cid in enumerate(cust_ids)}
    offer_to_idx = {oid: idx for idx, oid in enumerate(offer_ids)}

    # Chuyển customer_id và offer_id của từng biến hợp lệ thành chỉ số nguyên (0 .. n_cust-1 và 0 .. n_offers-1)
    c_idx = feas["customer_id"].map(cust_to_idx).to_numpy()
    o_idx = feas["offer_id"].map(offer_to_idx).to_numpy()

    n_cust = len(cust_ids)  # Số lượng khách hàng (tương ứng số ràng buộc "mỗi khách <= 1 offer")
    n_offers = len(offer_ids)  # Số lượng offer (tương ứng số ràng buộc "mỗi offer <= max_inventory")

    # Thiết lập hệ số hàm mục tiêu: tối đa hóa tổng expected_incremental_conversion
    # Vì scipy.optimize.milp mặc định giải bài toán MINIMIZE (c^T * x), nên cần đảo dấu (-)
    c = -feas["expected_incremental_conversion"].to_numpy(dtype=float)

    # Xây dựng tọa độ (row, col, val) cho ma trận ràng buộc A có kích thước (n_cust + n_offers) x n_vars:
    # - Nhóm hàng 0 .. n_cust-1: với mỗi khách hàng i, cộng các biến x_{i,j} thuộc khách i
    # - Nhóm hàng n_cust .. n_cust+n_offers-1: với mỗi offer j, cộng các biến x_{i,j} thuộc offer j
    rows = np.concatenate([c_idx, n_cust + o_idx])
    cols = np.concatenate([np.arange(n_vars), np.arange(n_vars)])
    vals = np.ones(2 * n_vars, dtype=float)  # Hệ số của mỗi biến x_{i,j} trong từng ràng buộc là 1

    # Tạo ma trận ràng buộc dạng thưa CSR
    A = csr_matrix((vals, (rows, cols)), shape=(n_cust + n_offers, n_vars))

    # Lấy trần tồn kho max_inventory theo đúng thứ tự offer_ids
    max_inv = offers.set_index("offer_id").loc[offer_ids, "max_inventory"].to_numpy(dtype=float)

    # Cận trên (ub) cho từng hàng ràng buộc:
    # - n_cust giá trị 1.0: mỗi khách hàng nhận tối đa 1 offer
    # - max_inv: mỗi offer j được gán tối đa max_inventory[j] lần
    upper_bounds = np.concatenate([np.ones(n_cust), max_inv])

    # Cận dưới (lb) đặt -inf vì bài toán chỉ giới hạn cận trên (<=), không ép cận dưới
    lower_bounds = np.full(n_cust + n_offers, -np.inf)

    # Đóng gói hệ ràng buộc tuyến tính lb <= A @ x <= ub
    constraints = LinearConstraint(A, lb=lower_bounds, ub=upper_bounds)

    # integrality = 1 cho mọi biến: ép x là số nguyên (kết hợp bounds [0, 1] => biến nhị phân {0, 1})
    integrality = np.ones(n_vars)
    bounds = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))

    # Gọi bộ giải MIP để tìm nghiệm x tối ưu
    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)

    # Kiểm tra nếu solver không tìm được nghiệm hợp lệ/tối ưu thì báo lỗi rõ ràng
    if not res.success:
        raise RuntimeError(f"MIP không tìm được nghiệm tối ưu: {res.message}")

    # Làm tròn nghiệm liên tục trả về của solver về số nguyên 0/1 và lọc các cặp được chọn
    feas["selected"] = np.rint(res.x).astype(int)
    chosen = feas[feas["selected"] == 1].copy()

    # Tổng hợp các chỉ số chính của phương án phân bổ tối ưu
    summary = {
        "status": res.message,
        "total_assigned": int(chosen["selected"].sum()),
        "total_incremental_conversion": float(chosen["expected_incremental_conversion"].sum()),
        "total_expected_cost": float(chosen["expected_cost"].sum()),
        "assigned_by_offer": chosen.groupby("offer_id")["selected"].count().to_dict(),
    }
    return chosen, summary
def export_allocation_results(
    chosen_df: pd.DataFrame,
    output_dir: Path
) -> Path:

    # Tạo thư mục output nếu chưa tồn tại
    output_dir.mkdir(parents=True, exist_ok=True)

    # Chọn các cột cần thiết để xuất kết quả
    allocation_df = chosen_df[
        [
            "customer_id",
            "offer_id",
            "expected_incremental_conversion",
            "expected_cost"
        ]
    ].copy()

    # Xuất kết quả thành file CSV
    output_path = output_dir / "voucher_allocation.csv"

    allocation_df.to_csv(
        output_path,
        index=False
    )

    return output_path


if __name__ == "__main__":

    # Xác định thư mục gốc dự án
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"

    # Chạy MIP
    chosen_df, summary = solve_offer_mip(data_dir)

    # In kết quả tổng hợp
    print("Trạng thái:", summary["status"])
    print("Tổng số offer đã gán:", summary["total_assigned"])
    print("Tổng incremental conversion kỳ vọng:", round(summary["total_incremental_conversion"], 4))
    print("Tổng chi phí kỳ vọng:", round(summary["total_expected_cost"], 2))
    print("Số lượng gán theo từng offer:", summary["assigned_by_offer"])

    # Xuất file CSV vào thư mục results
    output_path = export_allocation_results(
        chosen_df,
        project_root / "results"
    )

    print("File kết quả đã được xuất tại:", output_path)