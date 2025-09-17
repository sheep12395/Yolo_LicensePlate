import cv2
import pytesseract

# 設定 Tesseract OCR 的執行檔路徑
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# YOLO 模型設定
yolo_cfg = "yolov4.cfg"  # YOLO 設定檔
yolo_weights = "yolov4.weights"  # YOLO 權重文件
yolo_names = "obj.names"  # 物件名稱（車牌標籤）

# 加載 YOLO 模型
net = cv2.dnn.readNet(yolo_weights, yolo_cfg)
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# 設定影片路徑
video_path = 'input_video.mp4'
cap = cv2.VideoCapture(video_path)

# 確認影片是否打開成功
if not cap.isOpened():
    print("Error: Cannot open video file.")
    exit()

# 設定輸出影片
output_path = 'output_video_with_yolo_plates.mp4'
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
frame_size = (width, height)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, frame_size)

# 處理影片中的每一幀
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Finished processing video.")
        break

    # 將畫面轉為 Blob 格式供 YOLO 處理
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    detections = net.forward(output_layers)

    # 處理 YOLO 偵測結果
    for detection in detections:
        for obj in detection:
            scores = obj[5:]
            class_id = scores.argmax()
            confidence = scores[class_id]
            if confidence > 0.5:  # 檢測置信度閾值
                center_x, center_y, w, h = (obj[0:4] * [width, height, width, height]).astype("int")
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                # 確保框的範圍在影像邊界內
                x = max(0, x)
                y = max(0, y)
                w = min(w, width - x)
                h = min(h, height - y)

                # 繪製紅色框框
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

                # 提取車牌區域並進行 OCR
                try:
                    plate_region = frame[y:y + h, x:x + w]
                    plate_region_rgb = cv2.cvtColor(plate_region, cv2.COLOR_BGR2RGB)
                    plate_text = pytesseract.image_to_string(plate_region_rgb, config='--psm 8')
                    plate_text = ''.join(filter(str.isalnum, plate_text))

                    # 在框框上方顯示車牌號碼
                    cv2.putText(frame, plate_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                except Exception as e:
                    print(f"Error processing OCR: {e}")

    # 顯示處理後的畫面
    cv2.imshow('YOLO License Plate Detection', frame)

    # 寫入輸出影片
    out.write(frame)

    # 按 'q' 鍵退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 釋放資源
cap.release()
out.release()
cv2.destroyAllWindows()
print("Processed video saved as:", output_path)
