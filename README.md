# yt-dict

Luyện nghe – chép chính tả từng câu từ video YouTube (giống Daily Dictation).

Trang: https://vuthanhict.github.io/yt-dict/

- Mở trang, dán link YouTube, nạp phụ đề (bản chép lời YouTube hoặc file .srt/.vtt).
- Dữ liệu câu có thể lấy từ Google Sheet riêng tư qua một Apps Script (tab **Thư viện → Kết nối dữ liệu**);
  khi đã kết nối, link ngắn `https://vuthanhict.github.io/yt-dict/#VIDEO_ID` mở thẳng bài luyện.
- Hoặc mở link dạng `https://vuthanhict.github.io/yt-dict/#v=VIDEO_ID&z=...` có sẵn phụ đề
  (tạo bằng `python3 tools/make_link.py VIDEO_ID subtitles.vtt`).

Phụ đề chỉ nằm trong phần `#...` của link, không được lưu trong repo này.
