# Kịch bản demo 5 phút

Mở `bgl_test.html` bằng trình duyệt, không cần mạng. Các cửa sổ dưới đây nằm trong số được rút bằng seed 0 (`configs/demo.yaml`).

1. **Stream (1 phút 15).** Chọn 1.000 cửa sổ/giây, bấm Play. Nói: đây là 9.497 cửa sổ test theo thời gian. Mỗi template mới chỉ hỏi LLM một lần, nên cả kỳ test hết 663 lần gọi. Cuối kỳ v0.4 báo động 845 cửa sổ, luật severity 889, luật keyword 1.817, còn báo mọi cửa sổ có template mới là 4.941.
2. **Bắt đúng, cửa sổ 45946 (45 giây).** Dòng "machine check interrupt … parity error" là lỗi thật: xác suất A là 0,97 và dòng ở mức FATAL. Hai dòng khác cũng bị gắn cờ (E25, E1041) là dòng của bản dump, nhãn ghi là bình thường.
3. **Loại báo sai, cửa sổ 45091 (30 giây).** Template E1315 và E1316 chỉ là số liệu ngắt. LLM không chọn A, nên không có báo động.
4. **Bỏ sót, cửa sổ 41190 và 40433 (1 phút).** Dòng lỗi thật là "data storage interrupt" ở 41190 và "machine check interrupt" ở 40433. Cả hai thuộc template đã biết, nên cổng 2 không hỏi. Nói thẳng: v0.4 bỏ sót 3 trên 805 cửa sổ, cả 3 đều vì lý do này.
5. **Báo sai còn lại, cửa sổ 42753 (30 giây).** Các dòng "… exception …0" ghi giá trị 0 nhưng ở mức FATAL, nên LLM và severity cùng sai.
6. **Trade-off (1 phút).** So với Severity: F1 0,972 và 0,949, báo sai 43 và 85, bỏ sót 3 và 1. Nói thẳng: phần lớn kết quả đến từ severity. So với v0.3: F1 0,500, nhưng v0.3 gọi LLM ít hơn (187 đến 247 lần), nên H2-T không đạt.
