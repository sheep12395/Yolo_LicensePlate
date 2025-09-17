import cv2 # 圖片處理
import pytesseract #文字識別(OCR)

# 設定 Tesseract 執行檔路徑
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# 加載車牌檢測的預訓練 Haar 素材(物體檢測分類器)
cascade_path = "haarcascade_russian_plate_number.xml"
plate_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + cascade_path) # 創建分類器

# 讀取影片
video_path = '1.mp4'
cap = cv2.VideoCapture(video_path) #加載影片

# 確認影片是否打開成功
if not cap.isOpened():
    print("Error: Cannot open video file.") # 影片無法打開的錯誤信息
    exit() # 退出程式

# 設定輸出
output_path = 'output_video_with_plate_numbers.mp4' # 輸出影片的文件名
fps = int(cap.get(cv2.CAP_PROP_FPS)) # 讀取影片的幀率
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) # 讀取影片的寬度
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) # 讀取影片的高度
frame_size = (width, height) # 設定影像大小
fourcc = cv2.VideoWriter_fourcc(*'mp4v') # 設定影片格式
out = cv2.VideoWriter(output_path, fourcc, fps, frame_size) # 創建輸出的影片

# 處理影片中的每一幀
while cap.isOpened():
    ret, frame = cap.read() # 讀取每一幀
    if not ret: # 影片是否讀取完畢
        print("Finished processing video.") # 讀取完畢
        break # 結束while

    # 轉為灰階以提高檢測準確性
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 偵測車牌
    plates = plate_cascade.detectMultiScale(
        gray_frame, # 輸入灰階影像
        scaleFactor=1.1, # 調整圖像大小，增強檢測效果
        minNeighbors=5, # 最小相鄰區域的數量，太低會檢測到錯誤的區域
        minSize=(10, 10) # 檢測目標最小的大小
    )
    
    # 遍歷所有檢測到的車牌
    for (x, y, w, h) in plates: # x,y 是左上角，w,h 是寬高
        # 在原始影像上框住車牌
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

        # 提取車牌區域
        plate_region = frame[y:y + h, x:x + w]

        # 車牌區域轉成灰階
        plate_region_gray = cv2.cvtColor(plate_region, cv2.COLOR_BGR2GRAY)

        # 中值濾波去噪salt-pepper（比高斯濾波(平滑化)更適合去除噪點）
        plate_region_denoised = cv2.medianBlur(plate_region_gray, 3)

        # 選擇最佳閾值進行二值化(Otsu's)
        _, plate_region_binary = cv2.threshold(plate_region_denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 顯示處理過的車牌區域
        cv2.imshow('Processed Plate Region', plate_region_binary)

        # 使用 Tesseract OCR 進行文字識別
        plate_text = pytesseract.image_to_string(plate_region_binary, config='--psm 7')

        # 輸出識別的文字
        print("Detected plate text:", plate_text)

        # 清理文字（非字母和數字）
        plate_text = ''.join(filter(str.isalnum, plate_text))

        # 將車牌號碼顯示在畫面上
        cv2.putText(frame, plate_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # 顯示處理後的畫面
    cv2.imshow('License Plate Detection', frame)

    # 將處理後的畫面寫入輸出影片
    out.write(frame)

    # 按 'q' 鍵退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release() # 釋放資源
out.release() # 釋放資源
cv2.destroyAllWindows() # 關閉視窗
print("Processed video saved as:", output_path) # 處理完成的影片路徑
