# Bài tập cá nhân - Học máy

MSSV: 2001240377

## Tạo môi trường và chạy lại

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python 2001240377.py
```

Script đọc CSV cùng thư mục, cố định seed 377, ghi bốn biểu đồ PNG vào cùng thư mục và chạy không cần cửa sổ đồ họa.

CSV trong gói là bản nguyên trạng lấy lại từ gói dữ liệu lớp. Không dùng dữ liệu đã làm sạch làm tệp đầu vào nộp.