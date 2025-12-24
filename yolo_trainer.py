"""
通用的YOLO训练程序
支持视频读取、ROI选择、图像预处理、手动框选、数据标注和模型训练
适配任意目标识别任务（当前示例：排球识别）
"""
import sys
import os
import yaml
sys.path.append(r'F:\opencv\opencv\build\python\cv2\python-3.11')
os.add_dll_directory(r'F:\opencv\opencv\build\x64\vc16\bin')
import cv2
import numpy as np
import time
from typing import Tuple, Optional, List, Dict
import shutil

# 检查Ultralytics YOLO是否可用
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
    print("✓ YOLO可用")
except ImportError:
    YOLO_AVAILABLE = False
    print("✗ YOLO不可用，请安装: pip install ultralytics")
except OSError as e:
    YOLO_AVAILABLE = False
    print(f"✗ YOLO加载失败（系统错误）: {e}")


class WindowManager:
    """窗口管理类，用于创建和管理可调整大小的窗口"""
    
    @staticmethod
    def create_resizable_window(window_name: str, initial_size: Tuple[int, int] = None):
        """创建可调整大小的窗口"""
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_EXPANDED)
        
        if initial_size:
            cv2.resizeWindow(window_name, initial_size[0], initial_size[1])
        
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(window_name, cv2.WND_PROP_AUTOSIZE, cv2.WINDOW_NORMAL)
        
        print(f"✓ 创建可调整窗口: {window_name}")
    
    @staticmethod
    def fit_to_screen(frame: np.ndarray, max_height: int = 900) -> np.ndarray:
        """调整图像大小以适应屏幕"""
        h, w = frame.shape[:2]
        
        if h > max_height:
            scale = max_height / h
            new_width = int(w * scale)
            new_height = max_height
            return cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        return frame


class ImagePreprocessor:
    """图像预处理器 - 支持通过配置文件自定义预处理步骤"""
    
    def __init__(self, config: dict):
        self.config = config
        self.preprocess_enabled = config.get('preprocess', {}).get('enabled', True)
        
    def preprocess(self, roi: np.ndarray) -> np.ndarray:
        """
        预处理ROI区域
        如果enabled=False，直接返回灰度图
        否则根据配置文件进行预处理
        """
        if len(roi.shape) == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi.copy()
        
        if not self.preprocess_enabled:
            return gray
        
        preprocess_config = self.config.get('preprocess', {})
        
        # CLAHE增强对比度（可选）
        if preprocess_config.get('clahe_enabled', True):
            clahe_clip_limit = preprocess_config.get('clahe_clip_limit', 2.0)
            clahe_tile_grid_size = tuple(preprocess_config.get('clahe_tile_grid_size', [8, 8]))
            clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=clahe_tile_grid_size)
            gray = clahe.apply(gray)
        
        # 二值化（可选）
        if preprocess_config.get('binary_enabled', True):
            binary_method = preprocess_config.get('binary_method', 'adaptive')  # 'adaptive', 'threshold', 'otsu'
            
            if binary_method == 'adaptive':
                adaptive_block_size = preprocess_config.get('adaptive_block_size', 11)
                adaptive_c = preprocess_config.get('adaptive_c', 3)
                gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                            cv2.THRESH_BINARY, adaptive_block_size, adaptive_c)
            elif binary_method == 'threshold':
                binary_threshold = preprocess_config.get('binary_threshold', 130)
                _, gray = cv2.threshold(gray, binary_threshold, 255, cv2.THRESH_BINARY)
            elif binary_method == 'otsu':
                _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 形态学操作（可选）
        if preprocess_config.get('morph_enabled', True):
            morph_open_kernel = tuple(preprocess_config.get('morph_open_kernel', [1, 1]))
            morph_close_kernel = tuple(preprocess_config.get('morph_close_kernel', [1, 1]))
            
            if any(k > 0 for k in morph_open_kernel):
                kernel_open = np.ones(morph_open_kernel, np.uint8)
                gray = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel_open)
            
            if any(k > 0 for k in morph_close_kernel):
                kernel_close = np.ones(morph_close_kernel, np.uint8)
                gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel_close)
        
        # 噪声过滤（可选）
        if preprocess_config.get('denoise_enabled', False):
            min_area = preprocess_config.get('connected_components_min_area', 15)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(gray, connectivity=8)
            mask = np.zeros_like(gray)
            
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if area > min_area:
                    mask[labels == i] = 255
            
            gray = mask
        
        return gray


class YOLOTrainer:
    """通用的YOLO训练器"""
    
    def __init__(self, config_path: str = "train_config.yaml"):
        self.config_path = config_path
        self.config = self.load_config(config_path)
        self.preprocessor = ImagePreprocessor(self.config)
        self.yolo_available = YOLO_AVAILABLE
        
        # 从配置获取类别信息
        self.class_names = self.config.get('classes', ['volleyball'])  # 默认只有排球一个类别
        self.class_to_id = {name: idx for idx, name in enumerate(self.class_names)}
        
        print(f"✓ 加载配置: {config_path}")
        print(f"✓ 类别: {self.class_names}")
        
    def load_config(self, config_path: str) -> dict:
        """加载配置文件，合并默认配置"""
        default_config = self.get_default_config()
        
        if not os.path.exists(config_path):
            print(f"警告: 配置文件 {config_path} 不存在，使用默认配置")
            print(f"将创建默认配置文件: {config_path}")
            self.save_default_config(config_path, default_config)
            return default_config
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            if config is None:
                config = {}
            
            # 合并配置：文件中的配置优先
            merged_config = default_config.copy()
            for key in default_config.keys():
                if key in config:
                    if isinstance(default_config[key], dict) and isinstance(config[key], dict):
                        merged_config[key] = {**default_config[key], **config[key]}
                    else:
                        merged_config[key] = config[key]
            
            print(f"✓ 配置文件已加载: {config_path}")
            return merged_config
        except Exception as e:
            print(f"✗ 加载配置文件失败: {e}，使用默认参数")
            import traceback
            traceback.print_exc()
            return default_config
    
    def get_default_config(self) -> dict:
        """获取默认配置"""
        return {
            'classes': ['volleyball'],  # 类别列表
            'roi': {  # ROI配置
                'x': 0,
                'y': 0,
                'w': 640,
                'h': 480
            },
            'preprocess': {  # 预处理配置
                'enabled': True,
                'clahe_enabled': True,
                'clahe_clip_limit': 2.0,
                'clahe_tile_grid_size': [8, 8],
                'binary_enabled': True,
                'binary_method': 'adaptive',  # 'adaptive', 'threshold', 'otsu'
                'binary_threshold': 130,
                'adaptive_block_size': 11,
                'adaptive_c': 3,
                'morph_enabled': True,
                'morph_open_kernel': [1, 1],
                'morph_close_kernel': [1, 1],
                'denoise_enabled': False,
                'connected_components_min_area': 15
            },
            'training': {  # 训练配置
                'epochs': 50,
                'imgsz': 640,
                'batch_size': 8,
                'device': 'cuda'  # 'cuda' or 'cpu'
            }
        }
    
    def save_default_config(self, config_path: str, config: dict):
        """保存默认配置到文件"""
        try:
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
            print(f"✓ 已创建默认配置文件: {config_path}")
        except Exception as e:
            print(f"✗ 创建配置文件失败: {e}")
    
    def select_roi_from_video(self, video_source) -> Optional[Tuple[int, int, int, int]]:
        """
        从视频中选择ROI区域
        返回: (x, y, w, h) 或 None
        """
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            print(f"✗ 无法打开视频: {video_source}")
            return None
        
        print("\n=== ROI选择模式 ===")
        print("在视频窗口中拖拽鼠标选择ROI区域")
        print("按空格键暂停/继续")
        print("按S键确认选择")
        print("按Q键取消")
        
        WindowManager.create_resizable_window('ROI Selection', (1280, 720))
        
        selecting = False
        start_point = None
        end_point = None
        roi_coords = None
        paused = False
        
        def mouse_callback(event, x, y, flags, param):
            nonlocal selecting, start_point, end_point
            
            if event == cv2.EVENT_LBUTTONDOWN:
                selecting = True
                start_point = (x, y)
                end_point = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE and selecting:
                end_point = (x, y)
            elif event == cv2.EVENT_LBUTTONUP:
                selecting = False
                if start_point and end_point:
                    x1, y1 = start_point
                    x2, y2 = end_point
                    print(f"选择区域: ({min(x1, x2)}, {min(y1, y2)}) -> ({max(x1, x2)}, {max(y1, y2)})")
        
        cv2.setMouseCallback('ROI Selection', mouse_callback)
        
        ret, frame = cap.read()
        if not ret:
            cap.release()
            return None
        
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # 循环播放
                    continue
            
            display_frame = frame.copy()
            
            # 绘制ROI选择框
            if start_point and end_point:
                x1, y1 = start_point
                x2, y2 = end_point
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(display_frame, "ROI", (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # 显示已确认的ROI
            if roi_coords:
                x, y, w, h = roi_coords
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            
            cv2.putText(display_frame, "Press SPACE to pause, S to confirm, Q to quit", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            display_frame = WindowManager.fit_to_screen(display_frame, max_height=900)
            cv2.imshow('ROI Selection', display_frame)
            
            key = cv2.waitKey(30) & 0xFF
            
            if key == ord('q'):
                roi_coords = None
                break
            elif key == ord(' '):
                paused = not paused
            elif key == ord('s'):
                if start_point and end_point:
                    x1, y1 = start_point
                    x2, y2 = end_point
                    roi_coords = (min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
                    print(f"✓ ROI已确认: {roi_coords}")
                    # 不退出，允许继续调整或按Q确认
                else:
                    print("✗ 请先选择ROI区域")
        
        cap.release()
        cv2.destroyAllWindows()
        
        return roi_coords
    
    def collect_training_data(self, video_source, roi_coords: Optional[Tuple] = None, 
                            output_dir: Optional[str] = None):
        """
        收集训练数据
        支持手动框选目标并标注
        """
        # 获取或选择ROI
        if roi_coords is None:
            # 尝试从配置读取
            cfg_roi = self.config.get('roi', {})
            if all(k in cfg_roi for k in ('x', 'y', 'w', 'h')):
                roi_coords = (cfg_roi['x'], cfg_roi['y'], cfg_roi['w'], cfg_roi['h'])
                print(f"✓ 从配置加载ROI: {roi_coords}")
            else:
                print("配置中未找到ROI，请从视频中选择...")
                roi_coords = self.select_roi_from_video(video_source)
                if roi_coords is None:
                    print("✗ 未选择ROI，退出")
                    return None
        
        # 设置输出目录
        if output_dir is None:
            user_input = input("请输入保存文件夹路径（回车使用默认）: ").strip()
            if user_input:
                output_dir = user_input
            else:
                output_dir = self.get_unique_folder_name("yolo_training_data")
                print(f"使用默认文件夹: {output_dir}")
        
        # 创建输出目录
        images_dir = os.path.join(output_dir, "images")
        labels_dir = os.path.join(output_dir, "labels")
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(labels_dir, exist_ok=True)
        
        train_images_dir = os.path.join(images_dir, "train")
        val_images_dir = os.path.join(images_dir, "val")
        train_labels_dir = os.path.join(labels_dir, "train")
        val_labels_dir = os.path.join(labels_dir, "val")
        os.makedirs(train_images_dir, exist_ok=True)
        os.makedirs(val_images_dir, exist_ok=True)
        os.makedirs(train_labels_dir, exist_ok=True)
        os.makedirs(val_labels_dir, exist_ok=True)
        
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            print(f"✗ 无法打开视频: {video_source}")
            return None
        
        WindowManager.create_resizable_window('YOLO Training Data Collection', (1280, 720))
        
        print("\n=== YOLO训练数据收集模式 ===")
        print("【操作说明】")
        print("  空格键: 暂停/继续视频")
        print("  鼠标拖拽: 框选目标（排球）")
        print("  V键: 保存当前框选为标注（排球类别）")
        print("  C键: 清除当前所有标注")
        print("  D键: 删除最后一个标注")
        print("  S键: 保存当前ROI图像和所有标注")
        print("  T键: 切换训练集/验证集")
        print("  Q键: 退出")
        
        # 状态变量
        paused = False
        image_count = 0
        saved_count = 0
        is_train = True
        
        # 检查已有图像数量
        train_existing = [f for f in os.listdir(train_images_dir) if f.endswith(('.png', '.jpg'))] if os.path.exists(train_images_dir) else []
        val_existing = [f for f in os.listdir(val_images_dir) if f.endswith(('.png', '.jpg'))] if os.path.exists(val_images_dir) else []
        
        max_train_num = -1
        max_val_num = -1
        
        for filename in train_existing:
            if filename.startswith('image_') and (filename.endswith('.png') or filename.endswith('.jpg')):
                try:
                    num_str = filename.replace('image_', '').replace('.png', '').replace('.jpg', '')
                    num = int(num_str)
                    if num > max_train_num:
                        max_train_num = num
                except:
                    pass
        
        for filename in val_existing:
            if filename.startswith('image_') and (filename.endswith('.png') or filename.endswith('.jpg')):
                try:
                    num_str = filename.replace('image_', '').replace('.png', '').replace('.jpg', '')
                    num = int(num_str)
                    if num > max_val_num:
                        max_val_num = num
                except:
                    pass
        
        image_count = max(max_train_num, max_val_num) + 1
        
        if image_count > 0:
            print(f"\n检测到已有数据:")
            print(f"  训练集: {len(train_existing)} 张图像")
            print(f"  验证集: {len(val_existing)} 张图像")
            print(f"  将从编号 {image_count:04d} 开始继续保存")
        
        # 标注状态
        current_boxes = []  # [(x1, y1, x2, y2, class_id), ...] 相对于ROI的坐标
        
        # 手动框选模式
        manual_selecting = False
        manual_select_start = None
        manual_select_end = None
        current_display_frame = None
        paused_frame = None
        paused_processed_roi = None
        
        # 鼠标回调函数
        def mouse_callback(event, mouse_x, mouse_y, flags, param):
            nonlocal manual_selecting, manual_select_start, manual_select_end, current_display_frame
            
            if not paused or paused_frame is None:
                return
            
            orig_h, orig_w = paused_frame.shape[:2]
            
            if current_display_frame is not None:
                disp_h, disp_w = current_display_frame.shape[:2]
                
                scale_x = orig_w / disp_w if disp_w > 0 else 1.0
                scale_y = orig_h / disp_h if disp_h > 0 else 1.0
                
                orig_x = int(mouse_x * scale_x)
                orig_y = int(mouse_y * scale_y)
                
                orig_x = max(0, min(orig_x, orig_w - 1))
                orig_y = max(0, min(orig_y, orig_h - 1))
                
                x, y, w, h = roi_coords
                rel_x = orig_x - x
                rel_y = orig_y - y
                
                if 0 <= rel_x <= w and 0 <= rel_y <= h:
                    if event == cv2.EVENT_LBUTTONDOWN:
                        manual_selecting = True
                        manual_select_start = (rel_x, rel_y)
                        manual_select_end = (rel_x, rel_y)
                    elif event == cv2.EVENT_MOUSEMOVE and manual_selecting:
                        manual_select_end = (rel_x, rel_y)
                    elif event == cv2.EVENT_LBUTTONUP:
                        manual_selecting = False
                        if manual_select_start and manual_select_end:
                            x1, y1 = manual_select_start
                            x2, y2 = manual_select_end
                            x1, x2 = min(x1, x2), max(x1, x2)
                            y1, y2 = min(y1, y2), max(y1, y2)
                            
                            if abs(x2 - x1) > 5 and abs(y2 - y1) > 5:
                                print(f"已框选区域: ({x1}, {y1}) -> ({x2}, {y2})")
                                print("按V键保存为排球标注，或按C键清除")
        
        cv2.setMouseCallback('YOLO Training Data Collection', mouse_callback)
        
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("视频播放完毕")
                    break
                
                current_frame = frame.copy()
                
                # 提取ROI并预处理
                x, y, w, h = roi_coords
                if x + w <= frame.shape[1] and y + h <= frame.shape[0]:
                    roi = frame[y:y+h, x:x+w]
                    processed_roi = self.preprocessor.preprocess(roi)
                    
                    # 绘制处理结果
                    processed_frame = frame.copy()
                    
                    # 绘制ROI区域
                    cv2.rectangle(processed_frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                    cv2.putText(processed_frame, "ROI", (x, y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                    
                    # 显示预处理结果预览
                    if processed_roi.size > 0 and w > 0 and h > 0:
                        binary_display = cv2.cvtColor(processed_roi, cv2.COLOR_GRAY2BGR) if len(processed_roi.shape) == 2 else processed_roi
                        display_w = max(1, w // 2)
                        display_h = max(1, h // 2)
                        binary_display = cv2.resize(binary_display, (display_w, display_h))
                        if binary_display.shape[0] > 0 and binary_display.shape[1] > 0:
                            processed_frame[10:10+binary_display.shape[0], 
                                           processed_frame.shape[1]-binary_display.shape[1]-10:processed_frame.shape[1]-10] = binary_display
                    
                    # 显示标注信息
                    cv2.putText(processed_frame, f"Annotations: {len(current_boxes)}", 
                               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    cv2.putText(processed_frame, f"Mode: {'TRAIN' if is_train else 'VAL'}", 
                               (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    display_frame = WindowManager.fit_to_screen(processed_frame, max_height=900)
                    current_display_frame = display_frame
                    cv2.imshow('YOLO Training Data Collection', display_frame)
            else:
                # 暂停状态
                if paused_frame is not None:
                    processed_frame = paused_frame.copy()
                    
                    # 绘制ROI区域
                    x, y, w, h = roi_coords
                    cv2.rectangle(processed_frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                    cv2.putText(processed_frame, "ROI (PAUSED)", (x, y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                    
                    # 绘制已保存的标注
                    for x1, y1, x2, y2, class_id in current_boxes:
                        abs_x1, abs_y1 = x + int(x1), y + int(y1)
                        abs_x2, abs_y2 = x + int(x2), y + int(y2)
                        cv2.rectangle(processed_frame, (abs_x1, abs_y1), (abs_x2, abs_y2), (0, 255, 0), 2)
                        class_name = self.class_names[class_id] if class_id < len(self.class_names) else 'unknown'
                        cv2.putText(processed_frame, class_name, (abs_x1, abs_y1 - 5),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    # 绘制手动框选区域（紫色框）
                    if manual_select_start:
                        if manual_select_end:
                            x1 = min(manual_select_start[0], manual_select_end[0])
                            y1 = min(manual_select_start[1], manual_select_end[1])
                            x2 = max(manual_select_start[0], manual_select_end[0])
                            y2 = max(manual_select_start[1], manual_select_end[1])
                        else:
                            x1, y1 = manual_select_start
                            x2, y2 = manual_select_start
                        
                        abs_x1, abs_y1 = x + int(x1), y + int(y1)
                        abs_x2, abs_y2 = x + int(x2), y + int(y2)
                        cv2.rectangle(processed_frame, (abs_x1, abs_y1), (abs_x2, abs_y2), (255, 0, 255), 3)
                        overlay = processed_frame.copy()
                        cv2.rectangle(overlay, (abs_x1, abs_y1), (abs_x2, abs_y2), (255, 0, 255), -1)
                        cv2.addWeighted(overlay, 0.2, processed_frame, 0.8, 0, processed_frame)
                        cv2.rectangle(processed_frame, (abs_x1, abs_y1), (abs_x2, abs_y2), (255, 0, 255), 3)
                        
                        if manual_select_end and not manual_selecting:
                            label_text = "按V键保存，或按C键清除"
                            label_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                            label_y = max(abs_y1 - 15, 20)
                            cv2.rectangle(processed_frame, (abs_x1, label_y - label_size[1] - 4), 
                                         (abs_x1 + label_size[0] + 8, label_y), (255, 0, 255), -1)
                            cv2.putText(processed_frame, label_text, 
                                       (abs_x1 + 4, label_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    # 显示预处理结果预览
                    if paused_processed_roi is not None and paused_processed_roi.size > 0:
                        x, y, w, h = roi_coords
                        if w > 0 and h > 0:
                            binary_display = cv2.cvtColor(paused_processed_roi, cv2.COLOR_GRAY2BGR) if len(paused_processed_roi.shape) == 2 else paused_processed_roi
                            display_w = max(1, w // 2)
                            display_h = max(1, h // 2)
                            binary_display = cv2.resize(binary_display, (display_w, display_h))
                            if binary_display.shape[0] > 0 and binary_display.shape[1] > 0:
                                processed_frame[10:10+binary_display.shape[0], 
                                               processed_frame.shape[1]-binary_display.shape[1]-10:processed_frame.shape[1]-10] = binary_display
                    
                    # 显示状态信息
                    cv2.putText(processed_frame, "PAUSED - Manual Selection Mode", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
                    cv2.putText(processed_frame, "Drag to select, V to save, S to save image", (10, 60), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(processed_frame, "Press SPACE to continue", (10, 90), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    annotation_text = f"Annotations: {len(current_boxes)}"
                    if len(current_boxes) > 0:
                        annotation_text += f" [{', '.join(self.class_names[box[4]] if box[4] < len(self.class_names) else 'unknown' for box in current_boxes)}]"
                    cv2.putText(processed_frame, annotation_text, 
                               (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    cv2.putText(processed_frame, f"Mode: {'TRAIN' if is_train else 'VAL'}", 
                               (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    display_frame = WindowManager.fit_to_screen(processed_frame, max_height=900)
                    current_display_frame = display_frame
                    cv2.imshow('YOLO Training Data Collection', display_frame)
            
            key = cv2.waitKey(30) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):
                paused = not paused
                if paused:
                    paused_frame = current_frame.copy()
                    if x + w <= frame.shape[1] and y + h <= frame.shape[0]:
                        roi = frame[y:y+h, x:x+w]
                        paused_processed_roi = self.preprocessor.preprocess(roi)
                    print("已暂停，可以开始标注")
                else:
                    if len(current_boxes) > 0:
                        print(f"继续播放，清除 {len(current_boxes)} 个未保存的标注")
                    current_boxes = []
                    manual_select_start = None
                    manual_select_end = None
                    manual_selecting = False
                    print("继续播放")
            elif key == ord('v') and paused:  # V键保存当前框选为标注（排球）
                if manual_select_start and manual_select_end:
                    x1 = min(manual_select_start[0], manual_select_end[0])
                    y1 = min(manual_select_start[1], manual_select_end[1])
                    x2 = max(manual_select_start[0], manual_select_end[0])
                    y2 = max(manual_select_start[1], manual_select_end[1])
                    
                    # 检查是否在ROI内
                    if (0 <= x1 <= w and 0 <= y1 <= h and 0 <= x2 <= w and 0 <= y2 <= h):
                        # 默认类别为0（排球，第一个类别）
                        class_id = 0
                        current_boxes.append((x1, y1, x2, y2, class_id))
                        class_name = self.class_names[class_id] if class_id < len(self.class_names) else 'unknown'
                        print(f"✓ 已添加 {class_name} 的标注")
                        print(f"  当前共有 {len(current_boxes)} 个标注")
                        
                        # 清除选择框以便继续标注
                        manual_select_start = None
                        manual_select_end = None
                else:
                    print("✗ 没有选中的区域")
            elif key == ord('r') and paused:  # R键重置手动选择框
                manual_select_start = None
                manual_select_end = None
                manual_selecting = False
                print("已重置选择框")
            elif key == ord('s') and paused and paused_processed_roi is not None:
                if len(current_boxes) == 0:
                    print("✗ 没有标注，请先标注目标再保存")
                else:
                    # 保存图像和标注
                    h_img, w_img = paused_processed_roi.shape[:2]
                    
                    save_images_dir = train_images_dir if is_train else val_images_dir
                    save_labels_dir = train_labels_dir if is_train else val_labels_dir
                    
                    image_name = f"image_{image_count:04d}.png"
                    label_name = f"image_{image_count:04d}.txt"
                    
                    image_path = os.path.join(save_images_dir, image_name)
                    label_path = os.path.join(save_labels_dir, label_name)
                    
                    # 保存图像（预处理后的ROI）
                    cv2.imwrite(image_path, paused_processed_roi)
                    
                    # 保存YOLO格式标签
                    with open(label_path, 'w') as f:
                        for x1, y1, x2, y2, class_id in current_boxes:
                            # 转换为YOLO格式（归一化坐标）
                            x_center = ((x1 + x2) / 2.0) / w_img
                            y_center = ((y1 + y2) / 2.0) / h_img
                            width = abs(x2 - x1) / w_img
                            height = abs(y2 - y1) / h_img
                            
                            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                    
                    print(f"✓ 已保存: {image_name} ({len(current_boxes)} 个标注) -> {'训练集' if is_train else '验证集'}")
                    image_count += 1
                    saved_count += 1
                    
                    # 保存后不清除标注，可以继续添加标注并再次保存
                    print("  标注已保存，可以继续添加标注并再次按S保存（保存为新的图像）")
            elif key == ord('c') and paused:
                if len(current_boxes) > 0:
                    current_boxes = []
                    print("已清除所有标注（可以重新开始标注）")
                else:
                    print("当前没有标注")
            elif key == ord('d') and paused:
                if current_boxes:
                    removed = current_boxes.pop()
                    class_name = self.class_names[removed[4]] if removed[4] < len(self.class_names) else 'unknown'
                    print(f"已删除最后一个标注: {class_name}")
            elif key == ord('t'):
                is_train = not is_train
                print(f"切换到: {'训练集' if is_train else '验证集'}")
        
        cap.release()
        cv2.destroyAllWindows()
        
        # 创建data.yaml
        data_yaml = {
            'path': os.path.abspath(output_dir),
            'train': 'images/train',
            'val': 'images/val',
            'nc': len(self.class_names),
            'names': self.class_names
        }
        
        yaml_path = os.path.join(output_dir, "data.yaml")
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(data_yaml, f, default_flow_style=False, allow_unicode=True)
        
        print(f"\n✓ 数据收集完成!")
        print(f"  总图像数: {saved_count}")
        print(f"  训练集图像: {len([f for f in os.listdir(train_images_dir) if f.endswith(('.png', '.jpg'))])}")
        print(f"  验证集图像: {len([f for f in os.listdir(val_images_dir) if f.endswith(('.png', '.jpg'))])}")
        print(f"  配置文件: {yaml_path}")
        
        return yaml_path
    
    def train_model(self, data_yaml_path: str, epochs: Optional[int] = None, 
                   imgsz: Optional[int] = None, batch_size: Optional[int] = None):
        """
        训练YOLO模型
        """
        if not self.yolo_available:
            print("✗ YOLO不可用，无法训练")
            return None
        
        # 检查数据集
        if not os.path.exists(data_yaml_path):
            print(f"✗ 找不到数据集配置文件: {data_yaml_path}")
            return None
        
        try:
            with open(data_yaml_path, 'r', encoding='utf-8') as f:
                data_config = yaml.safe_load(f)
            
            dataset_path = data_config.get('path', '')
            if not os.path.isabs(dataset_path):
                yaml_dir = os.path.dirname(os.path.abspath(data_yaml_path))
                dataset_path = os.path.join(yaml_dir, dataset_path)
            dataset_path = os.path.abspath(dataset_path)
            
            train_rel_path = data_config.get('train', 'images/train')
            val_rel_path = data_config.get('val', 'images/val')
            
            train_path = os.path.join(dataset_path, train_rel_path)
            val_path = os.path.join(dataset_path, val_rel_path)
            
            train_images = sorted([f for f in os.listdir(train_path) if f.endswith(('.png', '.jpg', '.jpeg'))]) if os.path.exists(train_path) else []
            val_images = sorted([f for f in os.listdir(val_path) if f.endswith(('.png', '.jpg', '.jpeg'))]) if os.path.exists(val_path) else []
            
            print(f"\n数据集检查:")
            print(f"  训练集: {len(train_images)} 张图像")
            print(f"  验证集: {len(val_images)} 张图像")
            
            if len(train_images) == 0:
                print("✗ 错误: 训练集为空，无法训练")
                return None
            
            # 如果验证集为空，自动从训练集分割
            if len(val_images) == 0 and len(train_images) > 0:
                print(f"\n警告: 验证集为空，将从训练集中自动分割20%作为验证集")
                
                split_idx = int(len(train_images) * 0.8)
                val_count = len(train_images) - split_idx
                
                if val_count == 0:
                    print("  训练集图像太少，无法分割验证集（至少需要5张图像）")
                    return None
                
                print(f"  将移动 {val_count} 张图像到验证集")
                
                train_labels_rel = train_rel_path.replace('images/train', 'labels/train')
                val_labels_rel = val_rel_path.replace('images/val', 'labels/val')
                train_labels_dir = os.path.join(dataset_path, train_labels_rel)
                val_labels_dir = os.path.join(dataset_path, val_labels_rel)
                
                os.makedirs(val_path, exist_ok=True)
                os.makedirs(val_labels_dir, exist_ok=True)
                
                moved_count = 0
                for img_file in train_images[split_idx:]:
                    src_img = os.path.join(train_path, img_file)
                    dst_img = os.path.join(val_path, img_file)
                    if os.path.exists(src_img):
                        shutil.move(src_img, dst_img)
                    
                    label_file = img_file.rsplit('.', 1)[0] + '.txt'
                    src_label = os.path.join(train_labels_dir, label_file)
                    if os.path.exists(src_label):
                        dst_label = os.path.join(val_labels_dir, label_file)
                        shutil.move(src_label, dst_label)
                    
                    moved_count += 1
                
                print(f"  ✓ 已移动 {moved_count} 张图像和标签到验证集")
        except Exception as e:
            print(f"✗ 数据集检查失败: {e}")
            import traceback
            traceback.print_exc()
            return None
        
        # 使用配置中的训练参数
        training_config = self.config.get('training', {})
        epochs = epochs if epochs is not None else training_config.get('epochs', 50)
        imgsz = imgsz if imgsz is not None else training_config.get('imgsz', 640)
        batch_size = batch_size if batch_size is not None else training_config.get('batch_size', 8)
        device = training_config.get('device', 'cuda')
        
        print(f"\n开始训练YOLO模型...")
        print(f"  数据集: {data_yaml_path}")
        print(f"  Epochs: {epochs}")
        print(f"  图像大小: {imgsz}")
        print(f"  Batch Size: {batch_size}")
        print(f"  设备: {device}")
        
        try:
            # 创建YOLO模型（使用预训练权重）
            model = YOLO('yolo11n.pt')  # 或 'yolov8n.pt'
            
            # 开始训练
            results = model.train(
                data=data_yaml_path,
                epochs=epochs,
                imgsz=imgsz,
                batch=batch_size,
                device=device,
                project='runs/detect',
                name='train',
                exist_ok=True
            )
            
            print(f"\n✓ 训练完成!")
            
            # 查找最佳权重文件
            train_dir = 'runs/detect/train'
            weights_dir = os.path.join(train_dir, 'weights')
            best_weights = os.path.join(weights_dir, 'best.pt')
            
            if os.path.exists(best_weights):
                print(f"  最佳模型权重: {os.path.abspath(best_weights)}")
                return best_weights
            else:
                print(f"  训练输出目录: {os.path.abspath(train_dir)}")
                return train_dir
            
        except Exception as e:
            print(f"✗ 训练失败: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    @staticmethod
    def get_unique_folder_name(base_name):
        """生成不重复的文件夹名"""
        if not os.path.exists(base_name):
            return base_name
        
        counter = 1
        while True:
            folder_name = f"{base_name}_{counter}"
            if not os.path.exists(folder_name):
                return folder_name
            counter += 1


def main():
    """主函数"""
    print("=== 通用YOLO训练程序 ===")
    print("当前任务: 排球识别")
    print("\n功能菜单:")
    print("1. 收集训练数据（视频标注）")
    print("2. 训练YOLO模型")
    print("3. 从视频选择ROI区域")
    
    choice = input("\n请选择功能 (1/2/3): ").strip()
    
    # 配置文件路径
    config_path = "train_config.yaml"
    
    # 创建训练器
    trainer = YOLOTrainer(config_path)
    
    if choice == "1":
        print("\n=== 收集训练数据 ===")
        video_source = input("请输入视频路径（回车使用默认: test/1.mp4）: ").strip()
        if not video_source:
            video_source = "test/1.mp4"
        
        if not os.path.exists(video_source):
            print(f"✗ 视频文件不存在: {video_source}")
            return
        
        # 尝试从配置读取ROI，如果没有则提示选择
        roi_coords = None
        cfg_roi = trainer.config.get('roi', {})
        if all(k in cfg_roi for k in ('x', 'y', 'w', 'h')):
            use_config_roi = input(f"检测到配置中的ROI: {cfg_roi}，是否使用？(Y/n): ").strip().lower()
            if use_config_roi != 'n':
                roi_coords = (cfg_roi['x'], cfg_roi['y'], cfg_roi['w'], cfg_roi['h'])
        
        if roi_coords is None:
            select_roi = input("是否从视频中选择ROI？(Y/n): ").strip().lower()
            if select_roi != 'n':
                roi_coords = trainer.select_roi_from_video(video_source)
                if roi_coords:
                    # 保存ROI到配置
                    trainer.config['roi'] = {'x': roi_coords[0], 'y': roi_coords[1], 
                                             'w': roi_coords[2], 'h': roi_coords[3]}
                    with open(config_path, 'w', encoding='utf-8') as f:
                        yaml.dump(trainer.config, f, default_flow_style=False, allow_unicode=True)
                    print(f"✓ ROI已保存到配置文件: {config_path}")
        
        if roi_coords is None:
            print("✗ 未选择ROI，退出")
            return
        
        data_yaml = trainer.collect_training_data(video_source, roi_coords)
        if data_yaml:
            print(f"\n✓ 数据收集完成！")
            print(f"数据集配置文件: {data_yaml}")
            print("现在可以运行功能2进行训练")
    
    elif choice == "2":
        print("\n=== 训练YOLO模型 ===")
        data_yaml = input("请输入data.yaml路径（回车自动查找）: ").strip()
        
        if not data_yaml:
            # 自动查找data.yaml
            possible_paths = [
                "yolo_training_data/data.yaml",
                "yolo_training_data_1/data.yaml",
                "yolo_training_data_2/data.yaml",
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    data_yaml = path
                    print(f"自动找到: {data_yaml}")
                    break
        
        if not data_yaml or not os.path.exists(data_yaml):
            print("✗ 找不到data.yaml文件，请先运行功能1收集数据")
            return
        
        epochs_input = input("请输入训练轮数（回车使用配置默认值）: ").strip()
        epochs = int(epochs_input) if epochs_input else None
        
        batch_size_input = input("请输入batch_size（回车使用配置默认值）: ").strip()
        batch_size = int(batch_size_input) if batch_size_input else None
        
        trainer.train_model(data_yaml, epochs=epochs, batch_size=batch_size)
    
    elif choice == "3":
        print("\n=== 选择ROI区域 ===")
        video_source = input("请输入视频路径（回车使用默认: test/1.mp4）: ").strip()
        if not video_source:
            video_source = "test/1.mp4"
        
        if not os.path.exists(video_source):
            print(f"✗ 视频文件不存在: {video_source}")
            return
        
        roi_coords = trainer.select_roi_from_video(video_source)
        if roi_coords:
            # 保存ROI到配置
            trainer.config['roi'] = {'x': roi_coords[0], 'y': roi_coords[1], 
                                     'w': roi_coords[2], 'h': roi_coords[3]}
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(trainer.config, f, default_flow_style=False, allow_unicode=True)
            print(f"\n✓ ROI已保存到配置文件: {config_path}")
            print(f"ROI坐标: {roi_coords}")
    
    else:
        print("✗ 无效的选择")


if __name__ == "__main__":
    main()

