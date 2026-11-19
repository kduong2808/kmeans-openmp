# Nghiên cứu K-means tuần tự và song song bằng OpenMP

## Xem quá trình phân cụm bằng màu (2D / 3D)

Từ thư mục chứa `visualize.py`, chạy:

```powershell
python visualize.py
python visualize.py --d 3 --n 800 --k 4
python visualize.py --d 2 --mode serial --n 600 --k 5 --interval 900
```

Script tự biên dịch `kmeans.cpp` nếu cần, sau đó mở cửa sổ hiển thị. Cần `g++` có OpenMP trong PATH và Python có Tkinter (có trong bản cài Python chuẩn trên Windows); không cần cài thư viện Python bổ sung.

- Ban đầu điểm màu xám; sau mỗi vòng lặp, mỗi cụm có một màu cố định. Dấu **X** là tâm cụm sau bước cập nhật, `C1`, `C2`, … là mã cụm. Chú giải ghi số điểm trong từng cụm.
- Dùng **Tạm dừng**, **Bước tiếp**, **Về đầu** và thanh thời gian để quan sát thay đổi. Trong 3D, kéo chuột trái để xoay góc nhìn; hình dùng phép chiếu trực giao, trục X/Y/Z chỉ hướng tọa độ.
- Có thể chọn `--mode serial|assign|split|critical|merge`, `--threads 4`, `--seed 42`. Mặc định: 600 điểm, 4 cụm, 2D, `merge`, 4 luồng, 650 ms/bước.
- Dữ liệu là hỗn hợp Gaussian do C++ sinh. Giới hạn hiển thị: 10.000 điểm, 20 cụm, 2 hoặc 3 chiều. Nên dùng khoảng 300–1.000 điểm để dễ quan sát.

Cửa sổ đọc các trạng thái thật từ C++ qua `kmeans.exe --trace N K D mode threads seed`. Mỗi khung là trạng thái khởi tạo hoặc kết quả một vòng Lloyd hoàn chỉnh; chưa mô phỏng riêng từng phép tính khoảng cách. C++ có thể tính xong trước khi hoạt ảnh phát hết; các khung được giữ để xem lại. Sau khi chạy, C++ đối chiếu kết quả với bản tuần tự. Nếu đạt 200 vòng mà nhãn chưa ổn định, cửa sổ báo chưa hội tụ.

Chế độ benchmark và CSV vẫn dùng lệnh cũ. Không dùng thời gian của chế độ `--trace` để đánh giá tốc độ vì có thêm chi phí xuất trạng thái và hiển thị.

## 1. Thuật toán và căn cứ nghiên cứu

Srivastava và Nawfal cài đặt Lloyd trên bộ nhớ chia sẻ bằng cách giữ một vùng OpenMP, chia điểm cho các luồng, tính tổng cục bộ và dùng vùng tới hạn để hợp nhất. Thí nghiệm ở đây dùng cùng ý tưởng cho biến thể `critical` và bổ sung đối chứng theo từng bước trên CPU của máy. [Bài báo arXiv 2405.12052](https://arxiv.org/html/2405.12052)

1. Chọn K dòng dữ liệu khác nhau làm tâm ban đầu. Mọi phiên bản dùng cùng một tập điểm và cùng các tâm này.
2. Với mỗi điểm, tính bình phương khoảng cách Euclid đến từng tâm và gán vào tâm gần nhất. Khi bằng nhau, chọn chỉ số cụm nhỏ hơn.
3. Cộng tọa độ và đếm điểm trong mỗi cụm, sau đó tính tâm bằng tổng chia cho số điểm. Cụm rỗng giữ nguyên tâm.
4. Lặp cho đến khi nhãn ổn định hoặc chạm giới hạn 200 lượt. Mã dùng tiêu chí nhãn ổn định để các phiên bản có chung điều kiện dừng. Bài báo mô tả cả tiêu chí này và phép thử dựa trên độ dịch chuyển tâm.

Bản tuần tự gán nhãn và tính tâm trong hai lượt duyệt riêng. Ở bước gán, mọi điểm chỉ đọc các tâm hiện tại và ghi vào nhãn riêng. Ở bước tính tâm, nhiều điểm có thể cập nhật cùng một cụm. Các phiên bản song song tính tổng và số đếm riêng cho từng luồng để tránh tranh chấp khi duyệt dữ liệu. Tâm mới chỉ được sử dụng sau khi phép hợp nhất hoàn tất.

## 2. Các phiên bản và độ phức tạp

Gọi N là số điểm, K là số cụm, D là số chiều, T là số lượt và P là số luồng. Gán nhãn cần Θ(NKD) phép tính mỗi lượt. Cập nhật tâm tuần tự cần Θ(ND + KD). Bảng dùng mô hình phân chia tĩnh, bỏ qua chi phí khởi động, barrier và mất cân bằng.

| Mã | Thay đổi | Thời gian mô hình mỗi lượt |
| --- | --- | --- |
| serial | Hai lượt duyệt tuần tự | Θ(NKD + ND + KD) |
| assign | Chia điểm ở bước gán nhãn, cập nhật tâm tuần tự | O(⌈N/P⌉KD + ND + KD) |
| split | Chia cả hai lượt duyệt, hợp nhất qua critical | O(⌈N/P⌉(KD + D) + PKD) |
| critical | Gộp gán nhãn và tích lũy trong một lượt, giữ nhóm luồng xuyên suốt, hợp nhất qua critical | O(⌈N/P⌉(KD + D) + PKD) |
| merge | Giữ lượt duyệt gộp và nhóm luồng, chia hợp nhất theo cụm | O(⌈N/P⌉(KD + D) + ⌈K/P⌉PD) |

Nhân thời gian mỗi lượt với T để ước lượng toàn bộ vòng lặp. Tổng công của ba bản dùng bộ đệm cục bộ là O(T(NKD + PKD)). Các bản này dùng thêm O(PKD) bộ nhớ cho tổng và số đếm, với đệm giữa các vùng ghi của luồng để giảm false sharing. `serial` và `assign` dùng O(KD) cho tổng và tâm; cả năm phiên bản lưu O(ND + N) cho dữ liệu và nhãn. Khi K < P, bước hợp nhất theo cụm chỉ có tối đa K luồng làm việc. T phụ thuộc dữ liệu và khởi tạo. Nhận xét thực nghiệm T tỉ lệ với N trong bài báo không đủ để coi O(N²) là độ phức tạp chung của Lloyd.

## 3. Cách tái lập

Chạy từ thư mục dự án bằng PowerShell. Cần GCC từ MSYS2 UCRT64 trong PATH và Python 3.

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\kmeans-openmp\benchmark.ps1
~~~

Máy đo dùng Windows 64 bit, Intel Core i5-1145G7 (4 lõi vật lý, 8 luồng logic), 15,71 GiB RAM và GCC 16.1.0 từ MSYS2 UCRT64. Script biên dịch C++17 với `-O3 -march=native -fopenmp`, chạy kiểm thử rồi ghi `results.csv` và `summary.csv`. `-march=native` dùng tập lệnh của máy biên dịch. Có thể chạy ca riêng với cú pháp `kmeans.exe N K D repetitions max_threads seed`. Tham số `max_threads` là giới hạn của phép quét. Với giới hạn 8, chương trình thử 1, 2, 3, 4, 6 và 8 luồng.

Dữ liệu gồm hỗn hợp Gaussian tổng hợp với seed 42. Mỗi cấu hình chạy khởi động một lần, rồi chạy năm lần theo thứ tự xáo trộn. Đồng hồ đơn điệu độ phân giải cao đo thời gian từ lúc cấp phát vùng làm việc đến khi kết thúc Lloyd. Sinh dữ liệu, chọn tâm ban đầu, tính SSE phục vụ đối chiếu, kiểm tra và ghi CSV diễn ra ngoài phần đo. Ba bản hai lượt duyệt ghi riêng thời gian gán và cập nhật, kể cả đồng bộ của pha tương ứng. Hai bản gộp đo tổng. So sánh split với critical phản ánh chung tác động của việc gộp lượt duyệt và giữ nhóm luồng. So sánh critical với merge giữ nguyên hai thay đổi đó và thay cách hợp nhất. Tăng tốc S = thời gian trung vị tuần tự / thời gian trung vị của cấu hình. Hiệu suất E = S/P.

Kiểm thử so nhãn và số lượt chính xác, đối chiếu SSE và tâm theo sai số số thực. Các ca riêng kiểm tra đồng khoảng cách, cụm rỗng, một điểm, điều kiện giới hạn lượt, kích thước không chia hết và số chiều tổng quát. Trong benchmark, mọi lần chạy cũng được đối chiếu với bản tuần tự trên chính dữ liệu đầu vào.

## 4. Tác động của từng bước

Bảng sau dùng chung ca 1.000.000 điểm, K = 4, D = 3, hội tụ sau 28 lượt. Thời gian tính bằng ms. Các cột là trung vị riêng nên tổng hai pha có thể lệch trung vị toàn lượt chạy.

| Bản | Luồng | Gán nhãn | Tính tâm | Tổng | Tăng tốc |
| --- | ---: | ---: | ---: | ---: | ---: |
| serial | 1 | 298,04 | 140,08 | 439,09 | 1,00× |
| assign | 8 | 105,10 | 142,05 | 249,58 | 1,76× |
| split | 8 | 104,16 | 58,90 | 163,43 | 2,69× |
| critical | 8 | | | 193,44 | 2,27× |
| merge | 8 | | | 185,82 | 2,36× |

Ở ca này, song song hóa bước gán đưa thời gian của pha xuống còn 35% và phần cập nhật tâm trở thành pha lớn hơn. Song song hóa tiếp bước tính tâm giảm trung vị của pha này khoảng 59%. Gộp vòng lặp với vùng OpenMP bền vững cho thời gian cao hơn `split` trong ca K = 4 này. Với 100.000 điểm 2D, K = 8 và 4 luồng, sự thay đổi từ `split` sang `critical` cho kết quả 476,06 → 310,11 ms; đổi cách hợp nhất sang `merge` cho 245,91 ms. Việc chọn bản triển khai cần xét cả N, K, D và số luồng.

Chênh lệch giữa những cấu hình có khoảng min–max chồng lấn cần được kiểm tra thêm trước khi áp dụng cố định. Chẳng hạn, ở 500.000 điểm 2D với K = 8, `serial` dao động 1.988,80–4.373,62 ms, còn `merge` 8 luồng dao động 626,60–1.128,39 ms. Tốc độ tương đối đo với bản tuần tự bao gồm khác biệt về vòng lặp và hợp nhất, do đó E có thể vượt 100% ở một số phép đo. Số đo này không cô lập riêng hiệu quả của lõi hoặc SMT.


## 5. Cấu hình đo được trên máy

Mỗi hàng chọn cấu hình có trung vị thấp nhất trong 25 cấu hình được thử. Với ca 10.000 điểm, bản tuần tự được ưu tiên vì hai trung vị dẫn đầu chỉ chênh khoảng 0,1 ms.

| N | K | D | Lượt | Hội tụ | Tuần tự (ms) | Cấu hình chọn | Trung vị (ms) | Tăng tốc | Hiệu suất |
| ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: |
| 10.000 | 8 | 2 | 55 | Có | 8,96 | `serial` × 1 | 8,96 | 1,00× | 100,00% |
| 100.000 | 4 | 3 | 109 | Có | 406,62 | `merge` × 6 | 188,72 | 2,15× | 35,91% |
| 100.000 | 8 | 2 | 189 | Có | 925,51 | `merge` × 4 | 245,91 | 3,76× | 94,09% |
| 100.000 | 8 | 16 | 176 | Có | 4.269,18 | `merge` × 8 | 1.092,79 | 3,91× | 48,83% |
| 100.000 | 32 | 2 | 156 | Có | 2.136,23 | `merge` × 8 | 640,88 | 3,33× | 41,67% |
| 500.000 | 8 | 2 | 174 | Có | 4.132,85 | `merge` × 8 | 680,94 | 6,07× | 75,87% |
| 1.000.000 | 4 | 3 | 28 | Có | 439,09 | `split` × 8 | 163,43 | 2,69× | 33,58% |

Ở N = 100.000 và D = 2, tăng K từ 8 lên 32 làm thời gian tuần tự trung vị mỗi lượt tăng từ 4,90 lên 13,69 ms. Bộ sinh dữ liệu cũng thay đổi số thành phần Gaussian, vì vậy phép thử này kiểm tra tải thực nghiệm với K lớn hơn. Công thức trên cho biết chi phí tính khoảng cách tăng tuyến tính theo K khi giữ N, D và T.

Tổng cộng 875 lượt đo đã qua kiểm tra đối chiếu. Các cấu hình trong bảng được chọn trên dữ liệu tổng hợp, một seed và một phiên chạy trên máy. Với dữ liệu khác, có thể chạy lại phép quét để chọn số luồng. Kết quả thô giữ đủ năm lần lặp cho mỗi cấu hình, và summary.csv giữ trung vị, min–max, tăng tốc và hiệu suất.
