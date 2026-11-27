# Báo cáo: Phân loại đơn thử EEG – kích thích **Standard vs Target** (Nencki-Symfonia, oddball 3 kích thích)


## 1. Mục tiêu
Phân loại từng thử (single-trial) EEG thành **standard** hoặc **target** trong oddball.
So với phiên bản trước, lần này:
- **Chỉ dùng 2 loại kích thích standard và target.** Deviant/distractor bị loại khỏi toàn bộ huấn luyện và đánh giá; nhãn được kiểm tra chặt trong `common.load`.
- Báo cáo đủ **6 chỉ số**: ROC-AUC, Balanced Accuracy, Recall Target, Precision Target, Macro F1, Accuracy.
- Chạy lại **toàn bộ 10 mô hình**: 5 ML và 5 DL.

## 2. Dữ liệu
- Nguồn: Nencki-Symfonia EEG/ERP (GigaDB 100990, Dzianok et al., *GigaScience* 2022), bản mirror trên Kaggle `trungdttik55/nencki-symfonia-eeg-oddball` (định dạng BIDS, BrainVision).
- 42 người tham gia, 127 kênh, tần số lấy mẫu 1000 Hz.
- Mã sự kiện: `S 5` = standard, `S 6` = target, `S 7` = deviant (bỏ).
- Mỗi người thường có **498 standard + 81 target** (tỉ lệ ≈ 6,1 : 1). Ngoại lệ: sub-23 có 517/86, sub-24 có 497/81, sub-37 có 497/81, sub-38 có 583/96.

## 3. Tiền xử lý (`src/preprocess.py`)
1. Lọc chặn 50 Hz, lọc thông dải 0,1–40 Hz.
2. Hạ mẫu xuống 250 Hz. Bước này làm trên dữ liệu liên tục, sau bộ lọc 40 Hz, để tiết kiệm RAM.
3. Tham chiếu trung bình (average reference).
4. ICA (FastICA, 30 thành phần, fit trên bản lọc ≥ 1 Hz). Thành phần chớp mắt được phát hiện theo tương quan với Fp1/Fp2 và loại bỏ; trung bình khoảng 2 thành phần mỗi người.
5. Cắt epoch −200…796 ms (250 mẫu), hiệu chỉnh baseline −200…0 ms.

ERP trung bình toàn nhóm (n = 42) cho thấy rõ sóng **P300** với target ở vùng đỉnh–trung tâm. Ở Pz, chênh lệch target − standard trong cửa sổ 300–500 ms là **+4,97 µV**.

![ERP](results/erp.png)

## 4. Mô hình
| Nhóm | Mô hình | Đầu vào / đặc trưng |
|---|---|---|
| ML | LDA (shrinkage) | Biên độ trung bình theo các cửa sổ 50 ms (0–800 ms) × 127 kênh, chuẩn hoá z |
| ML | SVM-RBF (class_weight=balanced) | như trên |
| ML | Logistic Regression L2 (C=0,01, balanced) | như trên |
| ML | Random Forest (300 cây, balanced) | như trên |
| ML | xDAWN + Riemann (tangent space) + LR | PCA không gian 60 chiều → xDAWN covariance (4 bộ lọc) → tangent space |
| DL | EEGNet, ShallowFBCSPNet, Deep4Net, EEG-Inception-ERP, EEG-Conformer (braindecode 2.0) | Tín hiệu thô đã z-score theo kênh; AdamW (lr 1e-3), 40 epoch, cross-entropy có trọng số lớp, chọn epoch theo AUC trên 15% tập validation tách từ tập huấn luyện |

**Giao thức đánh giá:** trong từng người (*within-subject*), Stratified 5-fold CV (seed 0). Các chỉ số được tính trên từng fold, lấy trung bình 5 fold cho mỗi người, rồi báo cáo mean ± SD trên 42 người. Ngưỡng quyết định là **0,5** trên xác suất target. Lớp dương (positive class) cho Recall/Precision là **target**.

## 5. Kết quả (n = 42 người, mean ± SD)

| Mô hình | Loại | ROC-AUC | Balanced Acc | Recall Target | Precision Target | Macro F1 | Accuracy |
|---|---|---|---|---|---|---|---|
| **xDAWN+Riemann+LR** | ML | **0,964 ± 0,063** | **0,905 ± 0,075** | 0,841 ± 0,125 | 0,827 ± 0,141 | **0,900 ± 0,078** | **0,951 ± 0,040** |
| LDA (shrink) | ML | 0,959 ± 0,056 | 0,895 ± 0,077 | 0,817 ± 0,133 | 0,839 ± 0,136 | 0,897 ± 0,078 | **0,951 ± 0,037** |
| LogReg-L2 | ML | 0,952 ± 0,055 | 0,892 ± 0,070 | 0,833 ± 0,108 | 0,755 ± 0,141 | 0,874 ± 0,076 | 0,934 ± 0,044 |
| SVM-RBF | ML | 0,946 ± 0,062 | 0,831 ± 0,097 | 0,680 ± 0,193 | **0,842 ± 0,125** | 0,853 ± 0,096 | 0,940 ± 0,029 |
| Random Forest | ML | 0,924 ± 0,065 | 0,767 ± 0,094 | 0,553 ± 0,190 | 0,821 ± 0,104 | 0,797 ± 0,093 | 0,921 ± 0,026 |
| **EEGNet** | DL | 0,955 ± 0,053 | 0,896 ± 0,063 | 0,863 ± 0,088 | 0,707 ± 0,131 | 0,859 ± 0,074 | 0,919 ± 0,051 |
| EEG-Inception | DL | 0,952 ± 0,058 | 0,894 ± 0,068 | **0,885 ± 0,091** | 0,648 ± 0,141 | 0,837 ± 0,082 | 0,900 ± 0,062 |
| EEG-Conformer | DL | 0,933 ± 0,069 | 0,860 ± 0,081 | 0,823 ± 0,119 | 0,608 ± 0,147 | 0,808 ± 0,086 | 0,887 ± 0,059 |
| Deep4Net | DL | 0,932 ± 0,071 | 0,866 ± 0,076 | 0,869 ± 0,098 | 0,558 ± 0,137 | 0,789 ± 0,088 | 0,864 ± 0,072 |
| ShallowFBCSPNet | DL | 0,920 ± 0,094 | 0,837 ± 0,109 | 0,733 ± 0,193 | 0,689 ± 0,170 | 0,823 ± 0,103 | 0,911 ± 0,052 |

*Mốc tham chiếu:* luôn đoán "standard" cho Accuracy ≈ 0,86, Balanced Accuracy = 0,5, Recall Target = 0. Vì vậy với dữ liệu mất cân bằng này, Accuracy là chỉ số kém tin cậy nhất.

![So sánh 6 chỉ số](results/comparison.png)

### Kiểm định thống kê
- **Friedman** trên ROC-AUC theo từng người, 10 mô hình: p = 3·10⁻⁴². Các mô hình khác nhau có ý nghĩa thống kê.
- **Hạng trung bình theo AUC** (1 = tốt nhất): xDAWN+Riemann 1,95 · LDA 2,95 · EEGNet 4,05 · LogReg 4,33 · Inception 4,69 · SVM 5,33 · Conformer 7,38 · Shallow 7,71 · Deep4 7,79 · RF 8,81.
- **Wilcoxon signed-rank**, so sánh DL tốt nhất (EEGNet) với ML tốt nhất (xDAWN+Riemann+LR), n = 42:

| Chỉ số | Chênh lệch TB (EEGNet − xDAWN) | p |
|---|---|---|
| ROC-AUC | −0,009 | 1,2·10⁻⁵ |
| Balanced Accuracy | −0,009 | 0,0018 |
| Recall Target | **+0,022** | 0,030 |
| Precision Target | −0,120 | 2,0·10⁻¹¹ |
| Macro F1 | −0,042 | 7,7·10⁻¹¹ |
| Accuracy | −0,031 | 1,5·10⁻¹¹ |

## 6. Thảo luận
1. **Bài toán standard vs target tách biệt tốt.** 34/42 người đạt AUC ≥ 0,95 với mô hình tốt nhất của họ. Chỉ sub-07 dưới 0,8 (AUC tốt nhất 0,71); tiếp theo là sub-01 (0,84) và sub-41 (0,90). Nguyên nhân khả dĩ là P300 yếu hoặc nhiễu cao ở những người này.
2. **ML cổ điển dựa trên ERP vẫn ngang hoặc nhỉnh hơn DL.** Mức này xảy ra khi chỉ có khoảng 460 thử huấn luyện mỗi fold. xDAWN+Riemann tốt nhất trên ROC-AUC, Balanced Accuracy, Macro F1 và Accuracy. EEGNet là DL tốt nhất, kém xDAWN khoảng 0,01 AUC; chênh lệch nhỏ nhưng có ý nghĩa thống kê. Các mạng lớn (Deep4, Conformer) và Shallow (thiết kế cho nhịp vận động, không cho ERP) kém hơn rõ rệt.
3. **Đánh đổi Recall và Precision do cách xử lý mất cân bằng lớp, ở ngưỡng 0,5:**
   - Các mạng DL dùng loss có trọng số lớp nên dịch về phía target. Recall Target cao (Inception 0,885; Deep4 0,869; EEGNet 0,863) nhưng Precision thấp (0,56–0,71), kéo Macro F1 và Accuracy xuống.
   - LDA không cân bằng lớp, còn SVM/RF bảo thủ, nên Precision cao (0,82–0,84) nhưng Recall thấp hơn (RF chỉ 0,55).
   - ROC-AUC không phụ thuộc ngưỡng, và trên chỉ số này các mô hình top gần như ngang nhau. Vì vậy phần lớn khác biệt ở Precision/F1/Accuracy đến từ **vị trí ngưỡng**, không phải từ khả năng tách lớp.
4. **Chọn chỉ số chính:** ROC-AUC và Balanced Accuracy phản ánh đúng nhất khi lớp mất cân bằng 6:1. Accuracy cao (0,95) chỉ hơn mốc "đoán toàn standard" (0,86) khoảng 9 điểm. Nếu ứng dụng cần phát hiện target (ví dụ P300-speller, BCI) thì ưu tiên Recall; nếu cần ít báo động giả thì ưu tiên Precision. Có thể chỉnh ngưỡng theo mục tiêu.
5. **So với lần chạy trước** (`results/v1_old/`, cũng là standard vs target): BA và AUC gần như trùng, ví dụ xDAWN 0,906/0,964 trước so với 0,905/0,964 nay, EEGNet 0,895/0,956 so với 0,896/0,955. Pipeline mới (hạ mẫu trước ICA) cho kết quả ổn định.

---

## 7. Đánh giá Cross-Subject 10-Fold Cross-Validation

### Giao thức chia tập (`src/cv_ml.py`, `src/cv_dl.py`)
- Dùng **40 người** (`sub-01`…`sub-40`), **bỏ qua 2 người cuối** (`sub-41`, `sub-42`).
- Chia thành **10 fold liên tiếp**, mỗi fold lấy **4 người làm tập test** và **36 người còn lại làm tập train** (Fold 0: `sub-01..04`, Fold 1: `sub-05..08`, …, Fold 9: `sub-37..40`).
- Mỗi fold huấn luyện lại hoàn toàn từ đầu trên 36 người (~21.000 thử), chuẩn hoá đặc trưng/kênh chỉ dựa trên thống kê tập train, đánh giá trên 4 người chưa từng thấy (zero-shot cross-subject) ở ngưỡng **0,5** (target = lớp dương).
- Các mạng DL huấn luyện 20 epoch (AdamW `lr=1e-3`, chọn checkpoint tốt nhất theo validation AUC trên 15% dữ liệu tách từ 36 người train).

### Kết quả theo 10 fold (n = 10 fold, mean ± SD)

| Mô hình | Loại | ROC-AUC | Balanced Acc | Recall Target | Precision Target | Macro F1 | Accuracy |
|---|---|---|---|---|---|---|---|
| **EEG-Inception** | DL | **0,930 ± 0,062** | **0,860 ± 0,064** | 0,815 ± 0,110 | 0,607 ± 0,125 | **0,811 ± 0,068** | 0,892 ± 0,052 |
| ShallowFBCSPNet | DL | 0,925 ± 0,057 | 0,847 ± 0,062 | 0,804 ± 0,081 | 0,608 ± 0,175 | 0,799 ± 0,094 | 0,877 ± 0,085 |
| EEG-Conformer | DL | 0,924 ± 0,045 | 0,847 ± 0,053 | **0,831 ± 0,089** | 0,524 ± 0,111 | 0,773 ± 0,069 | 0,858 ± 0,062 |
| EEGNet | DL | 0,919 ± 0,065 | 0,856 ± 0,056 | 0,813 ± 0,089 | 0,580 ± 0,103 | 0,803 ± 0,059 | 0,887 ± 0,041 |
| **SVM-RBF** | ML | 0,911 ± 0,057 | 0,767 ± 0,086 | 0,559 ± 0,180 | **0,789 ± 0,053** | 0,793 ± 0,077 | **0,916 ± 0,019** |
| xDAWN+Riemann+LR | ML | 0,906 ± 0,056 | 0,832 ± 0,059 | 0,787 ± 0,100 | 0,519 ± 0,085 | 0,771 ± 0,055 | 0,865 ± 0,037 |
| Deep4Net | DL | 0,904 ± 0,068 | 0,838 ± 0,063 | 0,799 ± 0,111 | 0,524 ± 0,104 | 0,773 ± 0,062 | 0,865 ± 0,042 |
| LDA (shrink) | ML | 0,901 ± 0,077 | 0,787 ± 0,066 | 0,622 ± 0,104 | 0,719 ± 0,180 | 0,803 ± 0,077 | 0,906 ± 0,046 |
| LogReg-L2 | ML | 0,896 ± 0,080 | 0,835 ± 0,066 | 0,794 ± 0,101 | 0,523 ± 0,108 | 0,772 ± 0,067 | 0,864 ± 0,049 |
| Random Forest | ML | 0,873 ± 0,045 | 0,685 ± 0,066 | 0,398 ± 0,146 | 0,698 ± 0,064 | 0,713 ± 0,068 | 0,891 ± 0,014 |

![So sánh 10-fold Cross-Subject CV](results/cv_comparison.png)

### Kiểm định thống kê (Cross-Subject)
- **Friedman** trên ROC-AUC (10 mô hình): `p = 5,59·10⁻⁸` (trên 10 fold) và `p = 1,41·10⁻²⁷` (trên 40 người) → khác biệt giữa các mô hình có ý nghĩa thống kê rất cao.
- **Wilcoxon signed-rank** giữa DL tốt nhất (**EEG-Inception**) và ML tốt nhất (**SVM-RBF**):

| Chỉ số | Chênh lệch TB (Inception − SVM-RBF) | p (10 fold) | p (40 người) |
|---|---|---|---|
| ROC-AUC | **+0,019** | 0,00195 | 1,94·10⁻⁹ |
| Balanced Accuracy | **+0,093** | 0,00195 | 4,55·10⁻¹¹ |
| Recall Target | **+0,256** | 0,00195 | 3,56·10⁻⁸ |
| Precision Target | −0,182 | 0,00195 | 1,83·10⁻⁵ |
| Macro F1 | **+0,018** | 0,084 | 0,0125 |
| Accuracy | −0,025 | 0,0371 | 0,0391 |

### Nhận xét chính (Cross-Subject vs Within-Subject)
1. **Đảo chiều thứ hạng giữa DL và ML:** Khi gộp 36 người huấn luyện (~21.000 thử, gấp ~45 lần within-subject), **4/5 mô hình DL dẫn đầu toàn bảng** theo ROC-AUC (`EEG-Inception` 0,930 > `Shallow` 0,925 > `Conformer` 0,924 > `EEGNet` 0,919 > `SVM-RBF` 0,911). `EEG-Inception` vượt `SVM-RBF` trên cả 10/10 fold (`p = 0,00195`).
2. **Sự sụt giảm của ML liên cá nhân:** `xDAWN+Riemann+LR` giảm mạnh từ 0,964 (within-subject) xuống 0,906 (cross-subject) do bộ lọc không gian và ma trận hiệp phương sai thay đổi đáng kể giữa các cá nhân; ngược lại các mạng CNN/Transformer học được đặc trưng thời gian–không gian tổng quát tốt hơn khi có nhiều dữ liệu.
3. **Độ ổn định (SD) giữa các fold:** `EEG-Conformer` và `Random Forest` có độ lệch chuẩn ROC-AUC thấp nhất (`± 0,045`), trong khi `LDA` và `LogReg-L2` dao động lớn hơn (`± 0,077–0,080`). Phần lớn phương sai đến từ Fold 1 (`sub-05..08`, chứa `sub-07` khó) và Fold 3 (`sub-13..16`, chứa `sub-14`).
4. **Đánh đổi Recall / Precision ở ngưỡng 0,5:** Tương tự within-subject, các mạng DL (loss có trọng số lớp) đạt Recall Target cao (0,80–0,83) và Balanced Accuracy cao (0,84–0,86), trong khi `SVM-RBF` và `LDA` bảo thủ hơn nên có Precision Target (0,72–0,79) và Accuracy (0,91–0,92) cao hơn nhưng bỏ sót nhiều target hơn. Chi tiết đầy đủ theo từng fold và từng người lưu tại `results/cv_summary.md` và `results/cv_summary.csv`.
