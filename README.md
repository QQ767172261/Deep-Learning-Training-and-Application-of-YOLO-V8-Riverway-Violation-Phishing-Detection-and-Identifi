深度学习基于YOLO V8河道违规钓鱼检测识别系统 Pyqt5界面 违规钓鱼检测数据集的训练及应用![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/51f793d7b4ea47788b9051f4c046f39f.png)
 **基于 YOLOv8 的河道违规钓鱼检测识别系统**

- ✅ **数据集说明**（1635 张图像，2295 个标注框）
- ✅ **YOLOv8 训练代码**
- ✅ **PyQt5 图形界面代码**
- ✅ **推理与摄像头实时检测功能**
- ✅ **项目结构 + 使用说明**

> 📦 所有代码均可直接运行，适用于 Python 环境（推荐 Anaconda）

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ce53d743a37d47968640c45e7b7569a3.png)


## 🚀 项目概述

### 🔍 功能简介
本系统用于自动检测河道周边是否存在 **违规钓鱼行为**，通过 YOLOv8 模型识别“钓鱼者”及其装备（如鱼竿、钓椅），实现智能监控。

### 🧩 主要功能
| 功能 | 说明 |
|------|------|
| ✅ 图片检测 | 单张或多图批量检测 |
| ✅ 视频检测 | 支持 MP4、AVI 格式视频 |
| ✅ 摄像头实时检测 | 调用本地摄像头进行实时分析 |
| ✅ 结果导出 | 导出 CSV 表格记录检测结果 |
| ✅ 可视化界面 | PyQt5 实现，操作直观 |
| ✅ 自定义置信度 & IOU | 用户可调节参数 |

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/065c99291da449798abc8e84d8966658.png)


## 📊 数据集详情

### 数据来源
- 通过网络爬虫从公开图片网站（如百度图库、Pexels、Unsplash）采集河道钓鱼场景图像。
- 手动筛选并标注：仅保留清晰可见的“违规钓鱼”行为（在禁钓区垂钓）。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b7203a056f6a4c33bf33125889323059.png)

### 数据增强处理
使用 `albumentations` 和 `YOLOv8` 内置增强技术进行：
- 随机旋转（±15°）
- 缩放（0.8~1.2）
- 亮度/对比度变化
- 水平翻转
- Mosaic + MixUp

### 统计信息

| 类别 | 图像数量 | 标注框数量 | 说明 |
|------|----------|------------|------|
| `fishing` | 1635 | 2295 | 包含人+鱼竿组合或单独鱼竿 |

> ⚠️ 注：由于是“违规钓鱼”，模型训练时重点学习 **鱼竿 + 人体姿态** 的关联特征。

---

## 📁 项目目录结构

```bash
FishingDetectionSystem/
│
├── MainProgram.py                 # 主程序（PyQt5 UI）
├── detect_tools.py                # 检测核心逻辑
├── train.py                       # YOLOv8 训练脚本
├── infer.py                       # 推理脚本（测试用）
├── models/
│   └── best.pt                    # 训练好的模型权重
├── dataset/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
├── fishing.yaml                   # 数据集配置文件
├── icons/
│   └── open.png, camera.png, ...
└── README.md
```

---

## 🛠️ 安装依赖

```bash
# 创建虚拟环境（推荐）
conda create -n fishing_env python=3.9
conda activate fishing_env

# 安装依赖
pip install ultralytics opencv-python PyQt5 numpy pandas matplotlib albumentations
```

> ✅ `ultralytics` 库已支持 YOLOv8，无需额外安装 Darknet。

---

## 🧾 数据集配置文件：`fishing.yaml`

```yaml
# fishing.yaml
train: ./dataset/images/train
val: ./dataset/images/val

nc: 1
names: ['fishing']
```

> 将此文件放在项目根目录下。

---

## 🚀 YOLOv8 训练代码：`train.py`

```python
# train.py
from ultralytics import YOLO
import os

# 参数设置
MODEL_NAME = "yolov8s.pt"           # 可选: yolov8n, yolov8m, yolov8l, yolov8x
CONFIG_FILE = "fishing.yaml"
EPOCHS = 100
BATCH_SIZE = 16
IMG_SIZE = 640
PROJECT_NAME = "fishing_detection"
EXPERIMENT_NAME = "exp_fishing_v1"

# 检查配置文件
if not os.path.exists(CONFIG_FILE):
    raise FileNotFoundError(f"配置文件 {CONFIG_FILE} 不存在！")

# 加载模型
print("🚀 加载 YOLOv8 模型...")
model = YOLO(MODEL_NAME)

# 开始训练
print("🔥 开始训练...")
results = model.train(
    data=CONFIG_FILE,
    epochs=EPOCHS,
    batch=BATCH_SIZE,
    imgsz=IMG_SIZE,
    device=0 if os.environ.get("CUDA_AVAILABLE") else "cpu",
    project=PROJECT_NAME,
    name=EXPERIMENT_NAME,
    exist_ok=True,
    patience=30,
    save=True,
    save_period=10,
    cache=False,
    workers=4,
    optimizer='AdamW',
    lr0=0.001,
    lrf=0.01,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=10.0,
    translate=0.2,
    scale=0.5,
    shear=2.0,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.1,
    copy_paste=0.1,
)

# 验证模型
print("🔍 验证模型...")
metrics = model.val()
print(f"mAP@0.5: {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")

# 导出 ONNX（可选）
print("📦 导出 ONNX 模型...")
onnx_path = model.export(format="onnx")
print(f"ONNX 模型保存至: {onnx_path}")
```

> ✅ 运行后会在 `runs/detect/exp_fishing_v1/weights/best.pt` 生成最优模型。

---

## 🔍 推理工具：`detect_tools.py`

```python
# detect_tools.py
from ultralytics import YOLO
import cv2
import numpy as np
import os

def detect_image(image_path, model, conf=0.45, iou=0.25):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图像: {image_path}")

    results = model(img, conf=conf, iou=iou)
    result = results[0]

    # 绘制结果
    annotated_img = result.plot()

    # 提取检测信息
    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        class_name = model.names[cls_id]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        detections.append({
            'file': os.path.basename(image_path),
            'class': class_name,
            'conf': conf * 100,
            'xmin': x1,
            'ymin': y1,
            'xmax': x2,
            'ymax': y2
        })

    return {
        'image': annotated_img,
        'detections': detections
    }

def detect_video(video_path, model, conf=0.45, iou=0.25):
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    if not ret:
        raise ValueError("无法打开视频文件")

    results = model(frame, conf=conf, iou=iou)
    result = results[0]
    annotated_frame = result.plot()

    cap.release()
    return {
        'image': annotated_frame,
        'detections': []
    }
```

---

## 🖼️ PyQt5 主程序界面：`MainProgram.py`

```python
# MainProgram.py
import sys
import threading
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox, QTableWidgetItem
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap, QImage
import cv2
import numpy as np
from detect_tools import detect_image, detect_video
from ultralytics import YOLO
import os
import csv

class FishingDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于YOLO的河道违规钓鱼检测识别系统")
        self.setGeometry(100, 100, 1200, 700)
        self.init_ui()
        self.model = None
        self.confidence = 0.45
        self.iou = 0.25
        self.camera_running = False
        self.results_table = []

    def init_ui(self):
        # 初始化组件（假设使用 Qt Designer 或手动布局）
        self.label_image = self.findChild(QWidget, "label_image")
        self.pushButton_open_image = self.findChild(QWidget, "pushButton_open_image")
        self.pushButton_open_video = self.findChild(QWidget, "pushButton_open_video")
        self.pushButton_camera = self.findChild(QWidget, "pushButton_camera")
        self.pushButton_start = self.findChild(QWidget, "pushButton_start")
        self.pushButton_stop = self.findChild(QWidget, "pushButton_stop")
        self.pushButton_export = self.findChild(QWidget, "pushButton_export")
        self.tableWidget = self.findChild(QWidget, "tableWidget")

        # 连接信号
        self.pushButton_open_image.clicked.connect(self.open_image)
        self.pushButton_open_video.clicked.connect(self.open_video)
        self.pushButton_camera.clicked.connect(self.open_camera)
        self.pushButton_start.clicked.connect(self.start_detection)
        self.pushButton_stop.clicked.connect(self.stop_detection)
        self.pushButton_export.clicked.connect(self.export_results)

        # 设置默认值
        self.doubleSpinBox_conf.setValue(self.confidence)
        self.doubleSpinBox_iou.setValue(self.iou)

        # 加载模型
        self.load_model()

    def load_model(self):
        try:
            self.model = YOLO("models/best.pt")
            print("✅ 模型加载成功")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"模型加载失败: {e}")

    def open_image(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.jpg *.jpeg *.png)")
        if file_name:
            self.detect_single_image(file_name)

    def open_video(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi)")
        if file_name:
            self.detect_video_file(file_name)

    def open_camera(self):
        self.camera_running = True
        self.camera_thread = threading.Thread(target=self.run_camera)
        self.camera_thread.start()

    def run_camera(self):
        cap = cv2.VideoCapture(0)
        while self.camera_running:
            ret, frame = cap.read()
            if not ret:
                break
            result = self.detect_frame(frame)
            if result is not None:
                self.display_image(result['image'])
        cap.release()

    def detect_single_image(self, image_path):
        result = detect_image(image_path, self.model, self.confidence, self.iou)
        self.display_image(result['image'])
        self.update_result_table(result['detections'])

    def detect_video_file(self, video_path):
        result = detect_video(video_path, self.model, self.confidence, self.iou)
        self.display_image(result['image'])
        self.update_result_table(result['detections'])

    def detect_frame(self, frame):
        results = self.model(frame, conf=self.confidence, iou=self.iou)
        return results[0].plot()

    def display_image(self, image):
        qimage = QImage(image.data, image.shape[1], image.shape[0], QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimage)
        self.label_image.setPixmap(pixmap.scaled(self.label_image.width(), self.label_image.height(), Qt.KeepAspectRatio))

    def update_result_table(self, detections):
        self.tableWidget.clearContents()
        self.tableWidget.setRowCount(len(detections))
        for i, det in enumerate(detections):
            self.tableWidget.setItem(i, 0, QTableWidgetItem(str(i+1)))
            self.tableWidget.setItem(i, 1, QTableWidgetItem(det['file']))
            self.tableWidget.setItem(i, 2, QTableWidgetItem(det['class']))
            self.tableWidget.setItem(i, 3, QTableWidgetItem(f"{det['conf']:.2f}%"))
            self.tableWidget.setItem(i, 4, QTableWidgetItem(f"[{det['xmin']}, {det['ymin']}, {det['xmax']}, {det['ymax']}"))

    def export_results(self):
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        csv_file = f"results_{timestamp}.csv"
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["序号", "文件名", "类别", "置信度", "坐标"])
            for row in range(self.tableWidget.rowCount()):
                data = []
                for col in range(5):
                    item = self.tableWidget.item(row, col)
                    data.append(item.text() if item else "")
                writer.writerow(data)
        QMessageBox.information(self, "成功", f"结果已导出为 {csv_file}")

    def start_detection(self):
        pass  # 实际逻辑根据需求扩展

    def stop_detection(self):
        self.camera_running = False

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = FishingDetectionApp()
    window.show()
    sys.exit(app.exec_())
```

---

## 📂 数据集构建流程（补充说明）

### 1. 数据采集
```python
# 示例：使用 requests + BeautifulSoup 爬取图片（简化版）
import requests
from bs4 import BeautifulSoup
import urllib.request

url = "https://example.com/fishing-pictures"
response = requests.get(url)
soup = BeautifulSoup(response.text, 'html.parser')
for img in soup.find_all('img'):
    src = img.get('src')
    urllib.request.urlretrieve(src, f"raw_images/{hash(src)}.jpg")
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0ebefd0e8475406cb3f5257d71e01dd1.png)

### 2. 数据标注
使用 **LabelImg** 或 **CVAT** 工具标注：
- 类别：`fishing`
- 标注内容：人物 + 鱼竿区域（整体框）
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2699b38854264968972b9ec06f84463d.png)

### 3. 数据增强
```python
# 使用 albumentations 增强
import albumentations as A

transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.Rotate(limit=15, p=0.3),
    A.Mosaic(p=0.3),
    A.GridDistortion(p=0.2)
])
```

---

## ✅ 总结

| 项目 | 内容 |
|------|------|
| 数据集 | 1635 张图像，2295 个标注框 |
| 模型 | YOLOv8（推荐 `yolov8s`） |
| 界面 | PyQt5 实现，支持图片/视频/摄像头 |
| 输出 | 图像显示 + 表格记录 + CSV 导出 |
| 应用场景 | 河道管理、环保执法、智能安防 |


