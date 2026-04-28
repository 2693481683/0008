import cv2
import numpy as np
import random
import time
import json
import os
import winsound
import threading
import math
from collections import deque

class FaceDetector:
    """高级人脸检测器 - 支持DNN和Haar两种模式，带光线自适应和跟踪平滑"""
    
    def __init__(self, use_dnn=True):
        self.use_dnn = use_dnn
        self.face_cascade = None
        self.dnn_net = None
        
        # 跟踪平滑参数
        self.smoothing_factor = 0.7
        self.smoothed_face = None
        
        # 卡尔曼滤波参数
        self.kalman = None
        self.kalman_initialized = False
        
        # 光线自适应参数
        self.brightness_threshold = 40
        self.contrast_threshold = 20
        
        # 人脸丢失容忍帧数
        self.face_lost_frames = 0
        self.max_lost_frames = 15
        self.last_valid_face = None
    
    def load_model(self):
        """加载人脸检测模型"""
        if self.use_dnn:
            try:
                # 尝试加载DNN模型（更精确）
                modelFile = "res10_300x300_ssd_iter_140000_fp16.caffemodel"
                configFile = "deploy.prototxt"
                
                # 检查是否存在本地模型文件
                if os.path.exists(modelFile) and os.path.exists(configFile):
                    self.dnn_net = cv2.dnn.readNetFromCaffe(configFile, modelFile)
                else:
                    # 尝试使用OpenCV的samples路径
                    opencv_path = os.path.dirname(cv2.__file__)
                    sample_model_path = os.path.join(opencv_path, 'samples', 'dnn', 'face_detector')
                    
                    if os.path.exists(sample_model_path):
                        modelFile = os.path.join(sample_model_path, 'res10_300x300_ssd_iter_140000_fp16.caffemodel')
                        configFile = os.path.join(sample_model_path, 'deploy.prototxt')
                        if os.path.exists(modelFile) and os.path.exists(configFile):
                            self.dnn_net = cv2.dnn.readNetFromCaffe(configFile, modelFile)
                
                if self.dnn_net is not None:
                    print("✓ 已加载高精度DNN人脸检测模型")
                    return True
            except Exception as e:
                print(f"DNN模型加载失败: {e}，将使用Haar级联分类器")
        
        # 回退到Haar级联分类器
        return self._load_haar_cascade()
    
    def _load_haar_cascade(self):
        """加载Haar级联分类器"""
        cascade_paths = [
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',
            cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml',
            cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml',
            cv2.data.haarcascades + 'haarcascade_frontalface_alt_tree.xml'
        ]
        
        for path in cascade_paths:
            self.face_cascade = cv2.CascadeClassifier(path)
            if not self.face_cascade.empty():
                print(f"✓ 已加载Haar级联分类器: {os.path.basename(path)}")
                return True
        
        raise Exception("无法加载任何人脸检测模型，请检查OpenCV安装")
    
    def _init_kalman(self, x, y, w, h):
        """初始化卡尔曼滤波器"""
        self.kalman = cv2.KalmanFilter(8, 4)
        
        # 状态向量: [x, y, w, h, vx, vy, vw, vh]
        # 测量向量: [x, y, w, h]
        
        # 转移矩阵
        self.kalman.transitionMatrix = np.array([
            [1, 0, 0, 0, 1, 0, 0, 0],
            [0, 1, 0, 0, 0, 1, 0, 0],
            [0, 0, 1, 0, 0, 0, 1, 0],
            [0, 0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1]
        ], dtype=np.float32)
        
        # 测量矩阵
        self.kalman.measurementMatrix = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0]
        ], dtype=np.float32)
        
        # 过程噪声协方差
        self.kalman.processNoiseCov = np.eye(8, dtype=np.float32) * 0.03
        
        # 测量噪声协方差
        self.kalman.measurementNoiseCov = np.eye(4, dtype=np.float32) * 0.5
        
        # 初始化状态
        self.kalman.statePre = np.array([x, y, w, h, 0, 0, 0, 0], dtype=np.float32)
        self.kalman.statePost = np.array([x, y, w, h, 0, 0, 0, 0], dtype=np.float32)
        
        self.kalman_initialized = True
    
    def _apply_brightness_correction(self, gray):
        """光线自适应调节"""
        # 计算平均亮度
        brightness = np.mean(gray)
        
        # 计算对比度
        contrast = np.std(gray)
        
        # 自适应直方图均衡化
        if brightness < self.brightness_threshold or contrast < self.contrast_threshold:
            # 使用CLAHE进行局部对比度增强
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            return enhanced, True
        
        return gray, False
    
    def detect_face(self, frame):
        """检测人脸并应用平滑跟踪"""
        # 转换为灰度图
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 光线自适应调节
        gray, enhanced = self._apply_brightness_correction(gray)
        
        detected_face = None
        
        if self.use_dnn and self.dnn_net is not None:
            # DNN检测
            detected_face = self._detect_face_dnn(frame, gray)
        else:
            # Haar级联检测
            detected_face = self._detect_face_haar(gray)
        
        # 处理检测结果
        if detected_face is not None:
            x, y, w, h = detected_face
            
            # 重置丢失计数
            self.face_lost_frames = 0
            self.last_valid_face = detected_face
            
            # 卡尔曼滤波平滑
            if self.kalman_initialized:
                # 预测
                prediction = self.kalman.predict()
                
                # 更新
                measurement = np.array([x, y, w, h], dtype=np.float32)
                corrected = self.kalman.correct(measurement)
                
                # 使用校正后的位置
                smoothed_x = int(corrected[0])
                smoothed_y = int(corrected[1])
                smoothed_w = int(corrected[2])
                smoothed_h = int(corrected[3])
                
                # 确保在合理范围内
                smoothed_w = max(20, min(smoothed_w, frame.shape[1]))
                smoothed_h = max(20, min(smoothed_h, frame.shape[0]))
                
                return (smoothed_x, smoothed_y, smoothed_w, smoothed_h)
            else:
                # 初始化卡尔曼
                self._init_kalman(x, y, w, h)
                return detected_face
        else:
            # 人脸丢失
            self.face_lost_frames += 1
            
            # 如果丢失帧数在容忍范围内，使用卡尔曼预测或上一帧位置
            if self.face_lost_frames <= self.max_lost_frames:
                if self.kalman_initialized:
                    # 使用卡尔曼预测
                    prediction = self.kalman.predict()
                    pred_x = int(prediction[0])
                    pred_y = int(prediction[1])
                    pred_w = int(prediction[2])
                    pred_h = int(prediction[3])
                    
                    # 限制预测范围
                    pred_x = max(0, min(pred_x, frame.shape[1] - pred_w))
                    pred_y = max(0, min(pred_y, frame.shape[0] - pred_h))
                    
                    return (pred_x, pred_y, pred_w, pred_h)
                elif self.last_valid_face is not None:
                    return self.last_valid_face
            
            # 超过容忍帧数，重置
            self.kalman_initialized = False
            return None
    
    def _detect_face_dnn(self, frame, gray):
        """使用DNN检测人脸"""
        h, w = frame.shape[:2]
        
        # 预处理
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0)
        )
        
        # 检测
        self.dnn_net.setInput(blob)
        detections = self.dnn_net.forward()
        
        # 过滤结果
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            # 置信度阈值
            if confidence > 0.5:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x, y, x2, y2) = box.astype("int")
                faces.append((x, y, x2 - x, y2 - y, confidence))
        
        if len(faces) > 0:
            # 选择置信度最高的人脸
            faces.sort(key=lambda x: x[4], reverse=True)
            best = faces[0]
            return (best[0], best[1], best[2], best[3])
        
        return None
    
    def _detect_face_haar(self, gray):
        """使用Haar级联检测人脸"""
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        if len(faces) > 0:
            # 选择最大的人脸
            return max(faces, key=lambda rect: rect[2] * rect[3])
        
        return None


class GameTheme:
    """游戏主题管理"""
    
    def __init__(self):
        self.themes = {
            'classic': {
                'name': '经典',
                'backgrounds': [
                    (30, 30, 80),   # 深蓝
                    (30, 80, 30),   # 深绿
                    (80, 30, 30),   # 深红
                    (80, 80, 30),   # 深黄
                    (30, 80, 80),   # 深青
                ],
                'target_colors': {
                    'normal': (0, 255, 0),      # 绿
                    'bonus': (0, 255, 255),     # 黄
                    'speed': (255, 0, 0),       # 蓝
                    'obstacle': (0, 0, 255)     # 红（障碍）
                },
                'powerup_colors': {
                    'slow': (255, 255, 0),      # 青
                    'double': (255, 0, 255),    # 紫
                    'shield': (255, 255, 255),  # 白
                    'magnet': (0, 165, 255)     # 橙
                },
                'ui_color': (255, 255, 255)
            },
            'ocean': {
                'name': '海洋',
                'backgrounds': [
                    (80, 30, 0),    # 深蓝
                    (100, 50, 0),   # 海蓝
                    (120, 70, 0),   # 天蓝
                    (90, 40, 0),    # 深青
                    (110, 60, 0),   # 浅青
                ],
                'target_colors': {
                    'normal': (0, 255, 128),    # 青绿
                    'bonus': (255, 255, 0),     # 青黄
                    'speed': (255, 128, 0),     # 靛蓝
                    'obstacle': (0, 0, 139)     # 暗红
                },
                'powerup_colors': {
                    'slow': (255, 255, 128),    # 浅青
                    'double': (255, 128, 255),  # 浅紫
                    'shield': (255, 255, 255),  # 白
                    'magnet': (128, 165, 255)   # 浅橙
                },
                'ui_color': (255, 255, 255)
            },
            'forest': {
                'name': '森林',
                'backgrounds': [
                    (30, 60, 20),   # 深绿
                    (40, 80, 30),   # 草绿
                    (50, 100, 40),  # 叶绿
                    (35, 70, 25),   # 墨绿
                    (45, 90, 35),   # 翠绿
                ],
                'target_colors': {
                    'normal': (0, 128, 255),    # 橙
                    'bonus': (255, 0, 255),     # 粉
                    'speed': (0, 255, 255),     # 黄
                    'obstacle': (0, 100, 100)   # 橄榄
                },
                'powerup_colors': {
                    'slow': (128, 255, 255),    # 浅黄
                    'double': (255, 128, 128),  # 浅粉
                    'shield': (255, 255, 255),  # 白
                    'magnet': (128, 255, 128)   # 浅绿
                },
                'ui_color': (255, 255, 255)
            },
            'neon': {
                'name': '霓虹',
                'backgrounds': [
                    (40, 0, 40),     # 深紫
                    (50, 0, 60),     # 靛紫
                    (30, 0, 50),     # 暗紫
                    (45, 0, 55),     # 蓝紫
                    (35, 0, 45),     # 红紫
                ],
                'target_colors': {
                    'normal': (0, 255, 0),      # 荧光绿
                    'bonus': (255, 0, 255),     # 荧光粉
                    'speed': (0, 255, 255),     # 荧光黄
                    'obstacle': (255, 0, 0)     # 荧光红
                },
                'powerup_colors': {
                    'slow': (255, 255, 0),      # 荧光青
                    'double': (255, 128, 255),  # 亮粉
                    'shield': (255, 255, 255),  # 白
                    'magnet': (255, 128, 0)     # 荧光橙
                },
                'ui_color': (0, 255, 255)
            }
        }
        
        self.current_theme = 'classic'
    
    def get_theme(self, theme_name=None):
        """获取主题配置"""
        if theme_name and theme_name in self.themes:
            self.current_theme = theme_name
        return self.themes[self.current_theme]
    
    def get_available_themes(self):
        """获取可用主题列表"""
        return list(self.themes.keys())


class LevelSystem:
    """关卡系统 - 支持闯关模式"""
    
    def __init__(self):
        self.levels = self._create_levels()
        self.current_level_index = 0
        self.unlocked_levels = [0]
    
    def _create_levels(self):
        """创建关卡配置"""
        return [
            {
                'level_num': 1,
                'name': '新手训练',
                'theme': 'classic',
                'target_speed': 2.0,
                'spawn_interval': 2.5,
                'target_score': 100,
                'obstacle_chance': 0.0,
                'powerup_chance': 0.05,
                'description': '熟悉基本操作，捕捉目标得分'
            },
            {
                'level_num': 2,
                'name': '初级挑战',
                'theme': 'classic',
                'target_speed': 2.5,
                'spawn_interval': 2.2,
                'target_score': 200,
                'obstacle_chance': 0.1,
                'powerup_chance': 0.08,
                'description': '目标速度提升，注意躲避障碍'
            },
            {
                'level_num': 3,
                'name': '海洋探险',
                'theme': 'ocean',
                'target_speed': 3.0,
                'spawn_interval': 2.0,
                'target_score': 350,
                'obstacle_chance': 0.15,
                'powerup_chance': 0.1,
                'description': '探索海洋世界，收集特殊道具'
            },
            {
                'level_num': 4,
                'name': '森林冒险',
                'theme': 'forest',
                'target_speed': 3.5,
                'spawn_interval': 1.8,
                'target_score': 500,
                'obstacle_chance': 0.2,
                'powerup_chance': 0.12,
                'description': '深入神秘森林，挑战更高难度'
            },
            {
                'level_num': 5,
                'name': '霓虹都市',
                'theme': 'neon',
                'target_speed': 4.0,
                'spawn_interval': 1.5,
                'target_score': 750,
                'obstacle_chance': 0.25,
                'powerup_chance': 0.15,
                'description': '霓虹灯下的终极挑战'
            },
            {
                'level_num': 6,
                'name': '大师之路',
                'theme': 'neon',
                'target_speed': 5.0,
                'spawn_interval': 1.2,
                'target_score': 1000,
                'obstacle_chance': 0.3,
                'powerup_chance': 0.18,
                'description': '只有真正的大师才能通关'
            }
        ]
    
    def get_current_level(self):
        """获取当前关卡配置"""
        if 0 <= self.current_level_index < len(self.levels):
            return self.levels[self.current_level_index]
        return self.levels[0]
    
    def next_level(self):
        """进入下一关"""
        if self.current_level_index < len(self.levels) - 1:
            self.current_level_index += 1
            if self.current_level_index not in self.unlocked_levels:
                self.unlocked_levels.append(self.current_level_index)
            return True
        return False
    
    def unlock_level(self, level_index):
        """解锁关卡"""
        if level_index not in self.unlocked_levels:
            self.unlocked_levels.append(level_index)
    
    def is_level_unlocked(self, level_index):
        """检查关卡是否解锁"""
        return level_index in self.unlocked_levels
    
    def get_total_levels(self):
        """获取总关卡数"""
        return len(self.levels)


class UserProfile:
    """用户档案管理"""
    
    def __init__(self):
        self.users_file = "users.json"
        self.history_file = "game_history.json"
        self.current_user = None
        self.users = {}
        self.game_history = []
        
        self.load_data()
    
    def load_data(self):
        """加载用户数据"""
        # 加载用户信息
        if os.path.exists(self.users_file):
            try:
                with open(self.users_file, 'r', encoding='utf-8') as f:
                    self.users = json.load(f)
            except:
                self.users = {}
        
        # 加载游戏历史
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, 'r', encoding='utf-8') as f:
                    self.game_history = json.load(f)
            except:
                self.game_history = []
    
    def save_data(self):
        """保存用户数据"""
        try:
            with open(self.users_file, 'w', encoding='utf-8') as f:
                json.dump(self.users, f, ensure_ascii=False, indent=2)
        except:
            pass
        
        try:
            with open(self.history_file, 'w', encoding='utf-8') as f:
                json.dump(self.game_history, f, ensure_ascii=False, indent=2)
        except:
            pass
    
    def register_user(self, username):
        """注册新用户"""
        if username in self.users:
            return False, "用户名已存在"
        
        self.users[username] = {
            'high_score': 0,
            'total_games': 0,
            'total_score': 0,
            'best_level': 1,
            'play_time': 0,
            'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'settings': {
                'difficulty': 0,
                'theme': 'classic',
                'sound_enabled': True
            }
        }
        
        self.save_data()
        return True, "注册成功"
    
    def login_user(self, username):
        """用户登录"""
        if username not in self.users:
            return False, "用户不存在"
        
        self.current_user = username
        return True, f"欢迎回来, {username}!"
    
    def logout(self):
        """登出用户"""
        self.current_user = None
    
    def update_user_stats(self, score, level, game_mode, duration):
        """更新用户统计"""
        if not self.current_user:
            return
        
        user = self.users[self.current_user]
        
        # 更新最高分
        if score > user['high_score']:
            user['high_score'] = score
        
        # 更新最佳关卡
        if level > user['best_level']:
            user['best_level'] = level
        
        # 更新总统计
        user['total_games'] += 1
        user['total_score'] += score
        user['play_time'] += duration
        
        # 记录游戏历史
        history_entry = {
            'username': self.current_user,
            'score': score,
            'level': level,
            'game_mode': game_mode,
            'duration': round(duration, 2),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        
        self.game_history.append(history_entry)
        
        # 只保留最近100条记录
        if len(self.game_history) > 100:
            self.game_history = self.game_history[-100:]
        
        self.save_data()
    
    def get_user_high_score(self):
        """获取用户最高分"""
        if self.current_user and self.current_user in self.users:
            return self.users[self.current_user]['high_score']
        return 0
    
    def get_leaderboard(self, limit=10):
        """获取排行榜"""
        sorted_users = sorted(
            self.users.items(),
            key=lambda x: x[1]['high_score'],
            reverse=True
        )
        
        leaderboard = []
        for i, (username, data) in enumerate(sorted_users[:limit]):
            leaderboard.append({
                'rank': i + 1,
                'username': username,
                'high_score': data['high_score'],
                'total_games': data['total_games']
            })
        
        return leaderboard
    
    def get_user_history(self, limit=10):
        """获取用户游戏历史"""
        if not self.current_user:
            return []
        
        user_history = [
            h for h in self.game_history 
            if h['username'] == self.current_user
        ]
        
        return user_history[-limit:]
    
    def save_user_settings(self, difficulty, theme, sound_enabled=True):
        """保存用户设置"""
        if not self.current_user:
            return
        
        self.users[self.current_user]['settings'] = {
            'difficulty': difficulty,
            'theme': theme,
            'sound_enabled': sound_enabled
        }
        
        self.save_data()
    
    def get_user_settings(self):
        """获取用户设置"""
        if self.current_user and self.current_user in self.users:
            return self.users[self.current_user].get('settings', {
                'difficulty': 0,
                'theme': 'classic',
                'sound_enabled': True
            })
        
        return {
            'difficulty': 0,
            'theme': 'classic',
            'sound_enabled': True
        }


class SoundManager:
    """音效管理器"""
    
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.sound_lock = threading.Lock()
    
    def play(self, sound_type):
        """播放音效"""
        if not self.enabled:
            return
        
        def play_in_thread():
            with self.sound_lock:
                try:
                    if sound_type == 'score':
                        winsound.Beep(1000, 100)
                    elif sound_type == 'bonus':
                        winsound.Beep(1200, 150)
                        time.sleep(0.05)
                        winsound.Beep(1400, 150)
                    elif sound_type == 'level_up':
                        winsound.Beep(800, 100)
                        time.sleep(0.05)
                        winsound.Beep(1000, 100)
                        time.sleep(0.05)
                        winsound.Beep(1200, 200)
                    elif sound_type == 'game_over':
                        winsound.Beep(400, 300)
                    elif sound_type == 'pause':
                        winsound.Beep(600, 100)
                    elif sound_type == 'powerup':
                        winsound.Beep(1500, 200)
                    elif sound_type == 'hit_obstacle':
                        winsound.Beep(200, 200)
                    elif sound_type == 'countdown':
                        winsound.Beep(800, 50)
                    elif sound_type == 'start':
                        winsound.Beep(600, 100)
                        time.sleep(0.1)
                        winsound.Beep(800, 100)
                        time.sleep(0.1)
                        winsound.Beep(1000, 200)
                except:
                    pass
        
        sound_thread = threading.Thread(target=play_in_thread)
        sound_thread.daemon = True
        sound_thread.start()
    
    def toggle(self):
        """切换音效开关"""
        self.enabled = not self.enabled
        return self.enabled


class PowerUpSystem:
    """道具系统"""
    
    def __init__(self):
        self.powerups = []
        self.active_powerups = {}
        self.powerup_radius = 25
        
        # 道具配置
        self.powerup_configs = {
            'slow': {
                'name': '时间减速',
                'duration': 5.0,
                'description': '所有目标速度减半',
                'symbol': 'S'
            },
            'double': {
                'name': '双倍得分',
                'duration': 8.0,
                'description': '得分翻倍',
                'symbol': 'x2'
            },
            'shield': {
                'name': '防护罩',
                'duration': 6.0,
                'description': '免疫障碍物伤害',
                'symbol': 'O'
            },
            'magnet': {
                'name': '磁铁',
                'duration': 4.0,
                'description': '吸引附近目标',
                'symbol': 'M'
            }
        }
    
    def spawn_powerup(self, frame_width, frame_height):
        """生成道具"""
        if random.random() < 0.3:  # 30%概率生成道具
            powerup_types = list(self.powerup_configs.keys())
            p_type = random.choice(powerup_types)
            
            # 在屏幕边缘生成
            edge = random.randint(0, 3)
            
            if edge == 0:
                x = random.randint(self.powerup_radius, frame_width - self.powerup_radius)
                y = -self.powerup_radius
                dx = random.uniform(-0.5, 0.5)
                dy = 1.5
            elif edge == 1:
                x = frame_width + self.powerup_radius
                y = random.randint(self.powerup_radius, frame_height - self.powerup_radius)
                dx = -1.5
                dy = random.uniform(-0.5, 0.5)
            elif edge == 2:
                x = random.randint(self.powerup_radius, frame_width - self.powerup_radius)
                y = frame_height + self.powerup_radius
                dx = random.uniform(-0.5, 0.5)
                dy = -1.5
            else:
                x = -self.powerup_radius
                y = random.randint(self.powerup_radius, frame_height - self.powerup_radius)
                dx = 1.5
                dy = random.uniform(-0.5, 0.5)
            
            self.powerups.append({
                'x': x,
                'y': y,
                'dx': dx,
                'dy': dy,
                'type': p_type,
                'radius': self.powerup_radius
            })
    
    def update_powerups(self, frame_width, frame_height, face_center=None):
        """更新道具位置"""
        current_time = time.time()
        
        # 检查激活的道具是否过期
        for p_type in list(self.active_powerups.keys()):
            if current_time > self.active_powerups[p_type]:
                del self.active_powerups[p_type]
        
        # 更新道具位置
        for powerup in self.powerups[:]:
            # 磁铁效果：吸引道具到人脸
            if face_center and 'magnet' in self.active_powerups:
                fx, fy = face_center
                dx_to_face = fx - powerup['x']
                dy_to_face = fy - powerup['y']
                distance = np.sqrt(dx_to_face ** 2 + dy_to_face ** 2)
                
                if distance < 200:
                    # 吸引效果
                    attract_strength = 0.05
                    powerup['dx'] += dx_to_face * attract_strength
                    powerup['dy'] += dy_to_face * attract_strength
            
            powerup['x'] += powerup['dx']
            powerup['y'] += powerup['dy']
            
            # 移除超出屏幕的道具
            if (powerup['x'] < -powerup['radius'] * 2 or
                powerup['x'] > frame_width + powerup['radius'] * 2 or
                powerup['y'] < -powerup['radius'] * 2 or
                powerup['y'] > frame_height + powerup['radius'] * 2):
                self.powerups.remove(powerup)
    
    def check_collision(self, face_rect):
        """检测道具碰撞"""
        if face_rect is None:
            return None
        
        fx, fy, fw, fh = face_rect
        face_center_x = fx + fw // 2
        face_center_y = fy + fh // 2
        
        for powerup in self.powerups[:]:
            distance = np.sqrt(
                (face_center_x - powerup['x']) ** 2 +
                (face_center_y - powerup['y']) ** 2
            )
            
            collision_distance = min(fw, fh) // 2 + powerup['radius'] * 0.7
            
            if distance < collision_distance:
                # 激活道具
                p_type = powerup['type']
                config = self.powerup_configs[p_type]
                self.active_powerups[p_type] = time.time() + config['duration']
                
                # 移除道具
                self.powerups.remove(powerup)
                
                return p_type
        
        return None
    
    def is_active(self, powerup_type):
        """检查道具是否激活"""
        return powerup_type in self.active_powerups
    
    def get_remaining_time(self, powerup_type):
        """获取道具剩余时间"""
        if powerup_type in self.active_powerups:
            remaining = self.active_powerups[powerup_type] - time.time()
            return max(0, remaining)
        return 0


class ObstacleSystem:
    """障碍物系统"""
    
    def __init__(self):
        self.obstacles = []
        self.obstacle_radius = 35
    
    def spawn_obstacle(self, frame_width, frame_height, base_speed):
        """生成障碍物"""
        # 在屏幕边缘生成
        edge = random.randint(0, 3)
        speed = base_speed * 1.2
        
        if edge == 0:
            x = random.randint(self.obstacle_radius, frame_width - self.obstacle_radius)
            y = -self.obstacle_radius
            dx = random.uniform(-0.8, 0.8)
            dy = speed
        elif edge == 1:
            x = frame_width + self.obstacle_radius
            y = random.randint(self.obstacle_radius, frame_height - self.obstacle_radius)
            dx = -speed
            dy = random.uniform(-0.8, 0.8)
        elif edge == 2:
            x = random.randint(self.obstacle_radius, frame_width - self.obstacle_radius)
            y = frame_height + self.obstacle_radius
            dx = random.uniform(-0.8, 0.8)
            dy = -speed
        else:
            x = -self.obstacle_radius
            y = random.randint(self.obstacle_radius, frame_height - self.obstacle_radius)
            dx = speed
            dy = random.uniform(-0.8, 0.8)
        
        # 障碍物类型
        obstacle_type = random.choice(['normal', 'fast', 'big'])
        
        if obstacle_type == 'fast':
            dx *= 1.5
            dy *= 1.5
        elif obstacle_type == 'big':
            self.obstacle_radius = 45
        
        self.obstacles.append({
            'x': x,
            'y': y,
            'dx': dx,
            'dy': dy,
            'radius': self.obstacle_radius,
            'type': obstacle_type
        })
        
        # 重置半径
        self.obstacle_radius = 35
    
    def update_obstacles(self, frame_width, frame_height, slow_mode=False):
        """更新障碍物位置"""
        speed_multiplier = 0.5 if slow_mode else 1.0
        
        for obstacle in self.obstacles[:]:
            obstacle['x'] += obstacle['dx'] * speed_multiplier
            obstacle['y'] += obstacle['dy'] * speed_multiplier
            
            # 移除超出屏幕的障碍物
            if (obstacle['x'] < -obstacle['radius'] * 2 or
                obstacle['x'] > frame_width + obstacle['radius'] * 2 or
                obstacle['y'] < -obstacle['radius'] * 2 or
                obstacle['y'] > frame_height + obstacle['radius'] * 2):
                self.obstacles.remove(obstacle)
    
    def check_collision(self, face_rect):
        """检测障碍物碰撞"""
        if face_rect is None:
            return False
        
        fx, fy, fw, fh = face_rect
        face_center_x = fx + fw // 2
        face_center_y = fy + fh // 2
        
        for obstacle in self.obstacles[:]:
            distance = np.sqrt(
                (face_center_x - obstacle['x']) ** 2 +
                (face_center_y - obstacle['y']) ** 2
            )
            
            collision_distance = min(fw, fh) // 2 + obstacle['radius'] * 0.6
            
            if distance < collision_distance:
                return True
        
        return False
    
    def clear(self):
        """清除所有障碍物"""
        self.obstacles = []


class FaceGame:
    """主游戏类"""
    
    GAME_MODES = {
        'classic': '经典模式',
        'adventure': '闯关模式',
        'timed': '计时模式'
    }
    
    def __init__(self):
        # 游戏状态
        self.is_running = False
        self.is_paused = False
        self.game_over = False
        self.show_menu = True
        self.game_mode = 'classic'
        
        # 游戏参数
        self.score = 0
        self.level = 1
        self.multiplier = 1.0
        self.start_time = 0
        self.elapsed_time = 0
        
        # 计时模式参数
        self.timed_mode_duration = 60  # 60秒
        self.timed_mode_remaining = 0
        self.timed_mode_captures = 0
        self.timed_mode_missed = 0
        
        # 失败缓冲
        self.fail_buffer_active = False
        self.fail_buffer_start = 0
        self.fail_buffer_duration = 3.0
        
        # 倒计时
        self.countdown_active = False
        self.countdown_start = 0
        self.countdown_duration = 3.0
        
        # 难度设置
        self.difficulty_levels = [
            {"name": "简单", "speed": 2, "multiplier": 1.0, "level_up_score": 50},
            {"name": "中等", "speed": 3.5, "multiplier": 1.5, "level_up_score": 100},
            {"name": "困难", "speed": 5, "multiplier": 2.0, "level_up_score": 150}
        ]
        self.current_difficulty = 0
        
        # 目标参数
        self.targets = []
        self.target_radius = 30
        
        # 系统组件
        self.face_detector = None
        self.face_rect = None
        self.theme_manager = GameTheme()
        self.level_system = LevelSystem()
        self.user_profile = UserProfile()
        self.sound_manager = SoundManager()
        self.powerup_system = PowerUpSystem()
        self.obstacle_system = ObstacleSystem()
        
        # 摄像头
        self.cap = None
        self.frame_width = 800
        self.frame_height = 600
        
        # 提示信息
        self.notifications = []
        self.notification_duration = 2.5
        
        # 性能统计
        self.fps_counter = 0
        self.fps = 0
        self.fps_last_update = time.time()
        
        # 菜单选项
        self.menu_items = [
            '经典模式',
            '闯关模式', 
            '计时模式',
            '用户登录',
            '排行榜',
            '设置',
            '退出游戏'
        ]
        self.selected_menu_index = 0
        
        # 登录状态
        self.login_prompt = False
        self.username_input = ""
    
    def initialize_camera(self):
        """初始化摄像头 - 带完善的错误处理"""
        print("正在初始化摄像头...")
        
        # 尝试多个摄像头索引
        for cam_index in range(3):
            try:
                self.cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
                
                if self.cap.isOpened():
                    # 设置分辨率
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
                    
                    # 尝试读取一帧
                    ret, _ = self.cap.read()
                    
                    if ret:
                        # 获取实际分辨率
                        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        
                        if actual_width > 0 and actual_height > 0:
                            self.frame_width = actual_width
                            self.frame_height = actual_height
                        
                        print(f"✓ 摄像头 {cam_index} 初始化成功")
                        print(f"  分辨率: {self.frame_width}x{self.frame_height}")
                        return True
                    
                    self.cap.release()
            except Exception as e:
                print(f"摄像头 {cam_index} 初始化失败: {e}")
                continue
        
        # 所有摄像头都失败
        error_msg = (
            "无法访问摄像头！\n"
            "请检查以下几点：\n"
            "1. 摄像头是否被其他程序占用？\n"
            "2. 是否授予了摄像头权限？\n"
            "3. 摄像头驱动是否正常安装？\n"
            "4. 尝试在设备管理器中启用摄像头"
        )
        
        print("\n" + "=" * 50)
        print("错误: 摄像头初始化失败")
        print("=" * 50)
        print(error_msg)
        print("=" * 50)
        
        raise Exception("摄像头初始化失败")
    
    def initialize_face_detector(self):
        """初始化人脸检测器"""
        print("正在初始化人脸检测器...")
        
        try:
            self.face_detector = FaceDetector(use_dnn=True)
            self.face_detector.load_model()
            return True
        except Exception as e:
            print(f"人脸检测器初始化失败: {e}")
            print("尝试使用备用模式...")
            
            try:
                self.face_detector = FaceDetector(use_dnn=False)
                self.face_detector.load_model()
                return True
            except Exception as e2:
                raise Exception(f"人脸检测器初始化彻底失败: {e2}")
    
    def load_user_settings(self):
        """加载用户设置"""
        settings = self.user_profile.get_user_settings()
        
        self.current_difficulty = settings.get('difficulty', 0)
        theme_name = settings.get('theme', 'classic')
        self.theme_manager.get_theme(theme_name)
        self.sound_manager.enabled = settings.get('sound_enabled', True)
    
    def save_current_settings(self):
        """保存当前设置"""
        theme_name = self.theme_manager.current_theme
        self.user_profile.save_user_settings(
            difficulty=self.current_difficulty,
            theme=theme_name,
            sound_enabled=self.sound_manager.enabled
        )
    
    def add_notification(self, text, color=(255, 255, 255)):
        """添加提示信息"""
        self.notifications.append({
            'text': text,
            'color': color,
            'start_time': time.time()
        })
    
    def spawn_target(self):
        """生成新目标"""
        if self.game_mode == 'adventure':
            level_config = self.level_system.get_current_level()
            base_speed = level_config['target_speed']
        else:
            difficulty = self.difficulty_levels[self.current_difficulty]
            base_speed = difficulty['speed'] + (self.level - 1) * 0.5
        
        # 减速效果
        if self.powerup_system.is_active('slow'):
            base_speed *= 0.5
        
        # 在屏幕边缘生成目标
        edge = random.randint(0, 3)
        
        if edge == 0:
            x = random.randint(self.target_radius, self.frame_width - self.target_radius)
            y = -self.target_radius
            dx = random.uniform(-1, 1) * base_speed * 0.3
            dy = base_speed
        elif edge == 1:
            x = self.frame_width + self.target_radius
            y = random.randint(self.target_radius, self.frame_height - self.target_radius)
            dx = -base_speed
            dy = random.uniform(-1, 1) * base_speed * 0.3
        elif edge == 2:
            x = random.randint(self.target_radius, self.frame_width - self.target_radius)
            y = self.frame_height + self.target_radius
            dx = random.uniform(-1, 1) * base_speed * 0.3
            dy = -base_speed
        else:
            x = -self.target_radius
            y = random.randint(self.target_radius, self.frame_height - self.target_radius)
            dx = base_speed
            dy = random.uniform(-1, 1) * base_speed * 0.3
        
        # 随机目标类型
        rand_val = random.random()
        if rand_val < 0.6:
            target_type = 'normal'
        elif rand_val < 0.85:
            target_type = 'bonus'
        else:
            target_type = 'speed'
        
        # 获取主题颜色
        theme = self.theme_manager.get_theme()
        target_colors = theme['target_colors']
        
        color = target_colors['normal']
        points = 10
        
        if target_type == 'bonus':
            color = target_colors['bonus']
            points = 25
        elif target_type == 'speed':
            color = target_colors['speed']
            points = 15
            dx *= 1.5
            dy *= 1.5
        
        self.targets.append({
            'x': x,
            'y': y,
            'dx': dx,
            'dy': dy,
            'radius': self.target_radius,
            'color': color,
            'points': points,
            'type': target_type
        })
    
    def update_targets(self):
        """更新目标位置"""
        slow_mode = self.powerup_system.is_active('slow')
        speed_multiplier = 0.5 if slow_mode else 1.0
        
        for target in self.targets[:]:
            # 磁铁效果：吸引目标
            if self.face_rect and self.powerup_system.is_active('magnet'):
                fx, fy, fw, fh = self.face_rect
                face_center_x = fx + fw // 2
                face_center_y = fy + fh // 2
                
                dx_to_face = face_center_x - target['x']
                dy_to_face = face_center_y - target['y']
                distance = np.sqrt(dx_to_face ** 2 + dy_to_face ** 2)
                
                if distance < 250:
                    attract_strength = 0.03
                    target['dx'] += dx_to_face * attract_strength
                    target['dy'] += dy_to_face * attract_strength
            
            target['x'] += target['dx'] * speed_multiplier
            target['y'] += target['dy'] * speed_multiplier
            
            # 移除超出屏幕的目标
            if (target['x'] < -target['radius'] * 2 or
                target['x'] > self.frame_width + target['radius'] * 2 or
                target['y'] < -target['radius'] * 2 or
                target['y'] > self.frame_height + target['radius'] * 2):
                
                # 计时模式：记录错过的目标
                if self.game_mode == 'timed':
                    self.timed_mode_missed += 1
                
                self.targets.remove(target)
    
    def check_collision(self):
        """检测碰撞"""
        if self.face_rect is None:
            return
        
        fx, fy, fw, fh = self.face_rect
        face_center_x = fx + fw // 2
        face_center_y = fy + fh // 2
        
        # 检测目标碰撞
        for target in self.targets[:]:
            distance = np.sqrt(
                (face_center_x - target['x']) ** 2 +
                (face_center_y - target['y']) ** 2
            )
            
            collision_distance = min(fw, fh) // 2 + target['radius'] * 0.7
            
            if distance < collision_distance:
                # 计算得分
                if self.game_mode == 'adventure':
                    level_config = self.level_system.get_current_level()
                    base_multiplier = 1.0
                else:
                    difficulty = self.difficulty_levels[self.current_difficulty]
                    base_multiplier = difficulty['multiplier']
                
                # 双倍得分效果
                if self.powerup_system.is_active('double'):
                    base_multiplier *= 2.0
                
                points = int(target['points'] * base_multiplier * self.multiplier)
                self.score += points
                
                # 计时模式：记录捕捉数
                if self.game_mode == 'timed':
                    self.timed_mode_captures += 1
                
                # 音效
                if target['type'] == 'bonus':
                    self.sound_manager.play('bonus')
                else:
                    self.sound_manager.play('score')
                
                # 添加提示
                self.add_notification(f"+{points}分!", (0, 255, 0))
                
                # 移除目标
                self.targets.remove(target)
                
                # 检查关卡升级
                self.check_level_up()
        
        # 检测障碍物碰撞
        if self.obstacle_system.check_collision(self.face_rect):
            # 检查是否有护盾
            if not self.powerup_system.is_active('shield'):
                self.sound_manager.play('hit_obstacle')
                self.add_notification("撞到障碍物了!", (0, 0, 255))
                
                # 扣分
                penalty = 20
                self.score = max(0, self.score - penalty)
                
                # 经典模式：游戏结束
                if self.game_mode == 'classic':
                    self.start_fail_buffer()
            else:
                # 护盾保护
                self.add_notification("护盾抵挡了伤害!", (255, 255, 255))
        
        # 检测道具碰撞
        collected_powerup = self.powerup_system.check_collision(self.face_rect)
        if collected_powerup:
            self.sound_manager.play('powerup')
            config = self.powerup_system.powerup_configs[collected_powerup]
            self.add_notification(f"获得道具: {config['name']}!", (255, 0, 255))
    
    def check_level_up(self):
        """检查关卡升级"""
        if self.game_mode == 'adventure':
            # 闯关模式：检查是否达到目标分数
            level_config = self.level_system.get_current_level()
            if self.score >= level_config['target_score']:
                # 完成当前关卡
                if self.level_system.next_level():
                    self.level = self.level_system.get_current_level()['level_num']
                    new_level = self.level_system.get_current_level()
                    
                    # 切换主题
                    self.theme_manager.get_theme(new_level['theme'])
                    
                    self.sound_manager.play('level_up')
                    self.add_notification(f"关卡完成! 进入: {new_level['name']}", (255, 255, 0))
                else:
                    # 全部通关
                    self.add_notification("恭喜通关所有关卡!", (255, 215, 0))
        else:
            # 经典模式：正常升级
            difficulty = self.difficulty_levels[self.current_difficulty]
            level_up_score = difficulty['level_up_score'] * self.level
            
            if self.score >= level_up_score:
                self.level += 1
                self.multiplier = 1.0 + (self.level - 1) * 0.2
                
                # 切换背景颜色
                themes = self.theme_manager.get_theme()
                num_backgrounds = len(themes['backgrounds'])
                if num_backgrounds > 0:
                    self.theme_manager.current_background_index = (getattr(self.theme_manager, 'current_background_index', 0) + 1) % num_backgrounds
                
                self.sound_manager.play('level_up')
                self.add_notification(f"升级! 关卡 {self.level}", (255, 255, 0))
    
    def start_fail_buffer(self):
        """启动失败缓冲"""
        self.fail_buffer_active = True
        self.fail_buffer_start = time.time()
        self.is_paused = True
        
        self.add_notification("游戏即将结束! 按R键快速重启", (255, 0, 0))
    
    def start_countdown(self):
        """启动倒计时"""
        self.countdown_active = True
        self.countdown_start = time.time()
        self.sound_manager.play('start')
    
    def detect_face(self, frame):
        """检测人脸"""
        if self.face_detector:
            self.face_rect = self.face_detector.detect_face(frame)
    
    def draw_game(self, frame):
        """绘制游戏画面"""
        # 获取主题配置
        theme = self.theme_manager.get_theme()
        backgrounds = theme['backgrounds']
        
        # 选择背景颜色
        bg_index = (self.level - 1) % len(backgrounds) if backgrounds else 0
        bg_color = backgrounds[bg_index] if backgrounds else (30, 30, 80)
        
        # 创建背景
        background = np.full(frame.shape, bg_color, dtype=np.uint8)
        
        # 混合摄像头画面
        alpha = 0.65
        cv2.addWeighted(background, alpha, frame, 1 - alpha, 0, frame)
        
        # 绘制人脸
        self._draw_face(frame)
        
        # 绘制障碍物
        self._draw_obstacles(frame, theme)
        
        # 绘制目标
        self._draw_targets(frame)
        
        # 绘制道具
        self._draw_powerups(frame, theme)
        
        # 绘制UI
        self._draw_ui(frame, theme)
        
        # 绘制提示信息
        self._draw_notifications(frame)
        
        # 绘制倒计时
        if self.countdown_active:
            self._draw_countdown(frame)
        
        # 绘制失败缓冲
        if self.fail_buffer_active:
            self._draw_fail_buffer(frame)
        
        # 绘制暂停界面
        if self.is_paused and not self.fail_buffer_active:
            self._draw_pause_overlay(frame)
        
        # 绘制游戏结束界面
        if self.game_over:
            self._draw_game_over_overlay(frame)
        
        # 绘制FPS（调试用）
        self._draw_fps(frame)
        
        return frame
    
    def _draw_face(self, frame):
        """绘制人脸标记"""
        if self.face_rect is not None:
            x, y, w, h = self.face_rect
            
            # 基础矩形
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # 中心点
            center_x = x + w // 2
            center_y = y + h // 2
            cv2.circle(frame, (center_x, center_y), 5, (0, 255, 0), -1)
            
            # 碰撞检测区域
            radius = min(w, h) // 2
            
            # 护盾效果
            if self.powerup_system.is_active('shield'):
                cv2.circle(frame, (center_x, center_y), radius + 10, (255, 255, 255), 2)
                cv2.circle(frame, (center_x, center_y), radius + 15, (255, 255, 255), 1)
            
            # 磁铁效果
            if self.powerup_system.is_active('magnet'):
                cv2.circle(frame, (center_x, center_y), 250, (255, 165, 0), 1, cv2.LINE_AA)
            
            # 正常碰撞区域
            cv2.circle(frame, (center_x, center_y), radius, (0, 255, 0), 1, cv2.LINE_AA)
    
    def _draw_targets(self, frame):
        """绘制目标"""
        for target in self.targets:
            # 目标主体
            cv2.circle(frame, (int(target['x']), int(target['y'])),
                       target['radius'], target['color'], -1)
            
            # 边框
            cv2.circle(frame, (int(target['x']), int(target['y'])),
                       target['radius'], (255, 255, 255), 2)
            
            # 类型标记
            if target['type'] == 'bonus':
                cv2.putText(frame, "*", (int(target['x']) - 8, int(target['y']) + 8),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            elif target['type'] == 'speed':
                cv2.putText(frame, "S", (int(target['x']) - 6, int(target['y']) + 6),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    
    def _draw_obstacles(self, frame, theme):
        """绘制障碍物"""
        obstacle_color = theme['target_colors'].get('obstacle', (0, 0, 255))
        
        for obstacle in self.obstacle_system.obstacles:
            x = int(obstacle['x'])
            y = int(obstacle['y'])
            radius = obstacle['radius']
            
            # 障碍物主体（红色警告色）
            cv2.circle(frame, (x, y), radius, obstacle_color, -1)
            
            # 警告边框
            cv2.circle(frame, (x, y), radius, (255, 255, 255), 3)
            
            # X标记
            cv2.line(frame, (x - radius//2, y - radius//2),
                    (x + radius//2, y + radius//2), (255, 255, 255), 3)
            cv2.line(frame, (x + radius//2, y - radius//2),
                    (x - radius//2, y + radius//2), (255, 255, 255), 3)
    
    def _draw_powerups(self, frame, theme):
        """绘制道具"""
        powerup_colors = theme.get('powerup_colors', {
            'slow': (255, 255, 0),
            'double': (255, 0, 255),
            'shield': (255, 255, 255),
            'magnet': (0, 165, 255)
        })
        
        for powerup in self.powerup_system.powerups:
            p_type = powerup['type']
            color = powerup_colors.get(p_type, (255, 255, 255))
            config = self.powerup_system.powerup_configs[p_type]
            
            x = int(powerup['x'])
            y = int(powerup['y'])
            radius = powerup['radius']
            
            # 发光效果
            cv2.circle(frame, (x, y), radius + 5, color, 2)
            cv2.circle(frame, (x, y), radius, color, -1)
            cv2.circle(frame, (x, y), radius, (255, 255, 255), 2)
            
            # 道具符号
            symbol = config['symbol']
            font_scale = 0.8 if len(symbol) > 1 else 1.0
            
            text_size = cv2.getTextSize(symbol, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]
            text_x = x - text_size[0] // 2
            text_y = y + text_size[1] // 2
            
            cv2.putText(frame, symbol, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 3)
            cv2.putText(frame, symbol, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)
    
    def _draw_ui(self, frame, theme):
        """绘制UI界面"""
        # 计算游戏时间
        if self.is_running and not self.is_paused and not self.game_over and not self.countdown_active:
            self.elapsed_time = time.time() - self.start_time
        
        # UI颜色
        ui_color = theme.get('ui_color', (255, 255, 255))
        
        # 创建半透明面板
        panel_height = 100
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.frame_width, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        title_scale = 0.9
        value_scale = 1.1
        thickness = 2
        
        # 左侧：得分信息
        cv2.putText(frame, "得分", (20, 30), font, title_scale, (150, 150, 150), thickness)
        cv2.putText(frame, str(self.score), (20, 65), font, value_scale, (0, 255, 0), thickness + 1)
        
        # 获取当前难度名称
        if self.game_mode == 'adventure':
            level_config = self.level_system.get_current_level()
            level_name = level_config['name']
            target_score = level_config['target_score']
            progress_text = f"{self.score}/{target_score}"
        else:
            difficulty = self.difficulty_levels[self.current_difficulty]
            level_name = f"关卡 {self.level}"
            progress_text = f"倍率 x{self.multiplier:.1f}"
        
        # 中间：关卡/难度信息
        text_size = cv2.getTextSize(level_name, font, title_scale, thickness)[0]
        x = (self.frame_width - text_size[0]) // 2
        cv2.putText(frame, level_name, (x, 30), font, title_scale, (255, 255, 0), thickness)
        
        text_size = cv2.getTextSize(progress_text, font, 0.8, thickness)[0]
        x = (self.frame_width - text_size[0]) // 2
        cv2.putText(frame, progress_text, (x, 60), font, 0.8, (255, 255, 0), thickness)
        
        # 右侧：时间信息
        if self.game_mode == 'timed':
            # 计时模式：显示剩余时间
            if self.is_running and not self.is_paused and not self.game_over:
                elapsed = time.time() - self.start_time
                remaining = max(0, self.timed_mode_duration - elapsed)
            else:
                remaining = self.timed_mode_remaining
            
            minutes = int(remaining // 60)
            seconds = int(remaining % 60)
            time_str = f"{minutes:02d}:{seconds:02d}"
            
            # 倒计时警告
            if remaining < 10:
                time_color = (0, 0, 255)
            else:
                time_color = ui_color
            
            cv2.putText(frame, "剩余时间", (self.frame_width - 150, 30), font, title_scale, (150, 150, 150), thickness)
            cv2.putText(frame, time_str, (self.frame_width - 150, 65), font, value_scale, time_color, thickness + 1)
            
            # 显示捕捉效率
            efficiency_text = f"捕捉: {self.timed_mode_captures}"
            cv2.putText(frame, efficiency_text, (self.frame_width - 150, 90), font, 0.7, (0, 255, 255), 1)
        else:
            # 正常模式：显示已用时间
            minutes = int(self.elapsed_time // 60)
            seconds = int(self.elapsed_time % 60)
            time_str = f"{minutes:02d}:{seconds:02d}"
            
            cv2.putText(frame, "游戏时间", (self.frame_width - 150, 30), font, title_scale, (150, 150, 150), thickness)
            cv2.putText(frame, time_str, (self.frame_width - 150, 65), font, value_scale, ui_color, thickness + 1)
        
        # 难度标识
        if self.game_mode != 'adventure':
            difficulty = self.difficulty_levels[self.current_difficulty]
            cv2.putText(frame, f"难度: {difficulty['name']}", (self.frame_width - 150, 90), font, 0.7, (0, 255, 255), 1)
        
        # 显示活动道具
        self._draw_active_powerups(frame)
    
    def _draw_active_powerups(self, frame):
        """绘制活动道具状态"""
        y_position = 120
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        for p_type in ['slow', 'double', 'shield', 'magnet']:
            remaining = self.powerup_system.get_remaining_time(p_type)
            if remaining > 0:
                config = self.powerup_system.powerup_configs[p_type]
                text = f"{config['name']}: {remaining:.1f}s"
                
                # 不同道具不同颜色
                if p_type == 'slow':
                    color = (255, 255, 0)
                elif p_type == 'double':
                    color = (255, 0, 255)
                elif p_type == 'shield':
                    color = (255, 255, 255)
                else:
                    color = (0, 165, 255)
                
                cv2.putText(frame, text, (20, y_position), font, 0.6, color, 1)
                y_position += 25
    
    def _draw_notifications(self, frame):
        """绘制提示信息"""
        current_time = time.time()
        y_offset = 180
        
        for notification in self.notifications[:]:
            elapsed = current_time - notification['start_time']
            
            if elapsed > self.notification_duration:
                self.notifications.remove(notification)
                continue
            
            # 计算透明度
            alpha = 1.0 - (elapsed / self.notification_duration)
            
            # 绘制提示文本
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.2
            thickness = 3
            
            text = notification['text']
            color = notification['color']
            
            # 获取文本大小
            text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
            text_x = (self.frame_width - text_size[0]) // 2
            
            # 绘制文本阴影
            cv2.putText(frame, text, (text_x + 2, y_offset + 2), font, font_scale, (0, 0, 0), thickness)
            
            # 绘制文本
            cv2.putText(frame, text, (text_x, y_offset), font, font_scale, color, thickness)
            
            y_offset += 40
    
    def _draw_countdown(self, frame):
        """绘制倒计时"""
        elapsed = time.time() - self.countdown_start
        remaining = self.countdown_duration - elapsed
        
        if remaining <= 0:
            self.countdown_active = False
            self.start_time = time.time()
            return
        
        count = math.ceil(remaining)
        
        # 播放倒计时音效
        if count != getattr(self, '_last_countdown', -1):
            self.sound_manager.play('countdown')
            self._last_countdown = count
        
        # 绘制大数字
        overlay = frame.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 5
        thickness = 10
        
        text = str(count)
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        
        text_x = (self.frame_width - text_size[0]) // 2
        text_y = (self.frame_height + text_size[1]) // 2
        
        # 渐变效果
        if count == 1:
            color = (0, 255, 0)
        else:
            color = (255, 255, 255)
        
        cv2.putText(overlay, text, (text_x, text_y), font, font_scale, color, thickness)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    def _draw_fail_buffer(self, frame):
        """绘制失败缓冲界面"""
        elapsed = time.time() - self.fail_buffer_start
        remaining = self.fail_buffer_duration - elapsed
        
        if remaining <= 0:
            self.fail_buffer_active = False
            self.end_game()
            return
        
        overlay = frame.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # 标题
        cv2.putText(overlay, "游戏即将结束!", (self.frame_width // 2 - 150, self.frame_height // 2 - 40),
                   font, 1.5, (0, 0, 255), 3)
        
        # 倒计时
        count_text = f"{remaining:.1f}秒后结束"
        cv2.putText(overlay, count_text, (self.frame_width // 2 - 80, self.frame_height // 2 + 20),
                   font, 1, (255, 255, 255), 2)
        
        # 提示
        cv2.putText(overlay, "按R键快速重启", (self.frame_width // 2 - 100, self.frame_height // 2 + 70),
                   font, 0.8, (0, 255, 255), 2)
        
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    def _draw_pause_overlay(self, frame):
        """绘制暂停界面"""
        overlay = frame.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        cv2.putText(overlay, "暂停中", (self.frame_width // 2 - 80, self.frame_height // 2),
                   font, 2, (255, 255, 255), 4)
        cv2.putText(overlay, "按空格键继续", (self.frame_width // 2 - 120, self.frame_height // 2 + 50),
                   font, 1, (255, 255, 255), 2)
        cv2.putText(overlay, "按ESC返回菜单", (self.frame_width // 2 - 120, self.frame_height // 2 + 90),
                   font, 0.8, (200, 200, 200), 1)
        
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    def _draw_game_over_overlay(self, frame):
        """绘制游戏结束界面"""
        overlay = frame.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # 获取用户最高分
        user_high_score = self.user_profile.get_user_high_score()
        
        # 标题
        cv2.putText(overlay, "游戏结束!", (self.frame_width // 2 - 120, self.frame_height // 2 - 80),
                   font, 2, (0, 0, 255), 4)
        
        # 当前得分
        cv2.putText(overlay, f"最终得分: {self.score}", (self.frame_width // 2 - 100, self.frame_height // 2 - 20),
                   font, 1.2, (255, 255, 255), 3)
        
        # 最高记录
        high_score_text = f"最高记录: {max(self.score, user_high_score)}"
        cv2.putText(overlay, high_score_text, (self.frame_width // 2 - 100, self.frame_height // 2 + 30),
                   font, 1, (255, 215, 0), 2)
        
        # 新记录提示
        if self.score > user_high_score:
            cv2.putText(overlay, "新纪录!", (self.frame_width // 2 - 50, self.frame_height // 2 + 70),
                       font, 1, (0, 255, 0), 2)
        
        # 操作提示
        cv2.putText(overlay, "R键: 重新开始", (self.frame_width // 2 - 100, self.frame_height // 2 + 120),
                   font, 0.8, (255, 255, 255), 2)
        cv2.putText(overlay, "ESC键: 返回菜单", (self.frame_width // 2 - 100, self.frame_height // 2 + 150),
                   font, 0.8, (200, 200, 200), 1)
        
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
    
    def _draw_fps(self, frame):
        """绘制FPS（性能监控）"""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_last_update >= 1.0:
            self.fps = self.fps_counter
            self.fps_counter = 0
            self.fps_last_update = current_time
        
        # 只在FPS较低时显示
        if self.fps < 30:
            fps_color = (0, 0, 255)
        elif self.fps < 50:
            fps_color = (0, 255, 255)
        else:
            fps_color = (0, 255, 0)
        
        cv2.putText(frame, f"FPS: {self.fps}", (self.frame_width - 100, self.frame_height - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, fps_color, 1)
    
    def draw_menu(self, frame):
        """绘制主菜单"""
        # 创建半透明背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.frame_width, self.frame_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # 标题
        title = "人脸识别小游戏"
        title_size = cv2.getTextSize(title, font, 2, 4)[0]
        cv2.putText(frame, title, 
                   ((self.frame_width - title_size[0]) // 2, 80),
                   font, 2, (255, 255, 0), 4)
        
        # 副标题
        subtitle = "用你的脸来玩游戏!"
        subtitle_size = cv2.getTextSize(subtitle, font, 1, 2)[0]
        cv2.putText(frame, subtitle,
                   ((self.frame_width - subtitle_size[0]) // 2, 130),
                   font, 1, (200, 200, 200), 2)
        
        # 当前用户
        if self.user_profile.current_user:
            user_text = f"当前用户: {self.user_profile.current_user}"
            cv2.putText(frame, user_text, (20, self.frame_height - 30),
                       font, 0.7, (0, 255, 255), 1)
        
        # 菜单选项
        start_y = 200
        spacing = 50
        
        for i, item in enumerate(self.menu_items):
            # 选中状态
            if i == self.selected_menu_index:
                color = (0, 255, 0)
                prefix = "> "
                thickness = 3
            else:
                color = (255, 255, 255)
                prefix = "  "
                thickness = 2
            
            text = prefix + item
            text_size = cv2.getTextSize(text, font, 1.2, thickness)[0]
            x = (self.frame_width - text_size[0]) // 2
            y = start_y + i * spacing
            
            cv2.putText(frame, text, (x, y), font, 1.2, color, thickness)
        
        # 操作提示
        cv2.putText(frame, "↑↓ 选择 | 回车 确认 | ESC 退出",
                   ((self.frame_width - 350) // 2, self.frame_height - 60),
                   font, 0.8, (150, 150, 150), 1)
        
        return frame
    
    def handle_menu_keyboard(self, key):
        """处理菜单键盘输入"""
        key = key & 0xFF
        
        # 上箭头
        if key == 82 or key == 2490368:
            self.selected_menu_index = (self.selected_menu_index - 1) % len(self.menu_items)
        
        # 下箭头
        elif key == 84 or key == 2621440:
            self.selected_menu_index = (self.selected_menu_index + 1) % len(self.menu_items)
        
        # 回车键
        elif key == 13:
            self.execute_menu_action()
        
        # ESC键
        elif key == 27:
            return False
        
        return True
    
    def execute_menu_action(self):
        """执行菜单选项"""
        action = self.menu_items[self.selected_menu_index]
        
        if action == '经典模式':
            self.game_mode = 'classic'
            self.start_game()
        
        elif action == '闯关模式':
            self.game_mode = 'adventure'
            self.level_system.current_level_index = 0
            self.start_game()
        
        elif action == '计时模式':
            self.game_mode = 'timed'
            self.start_game()
        
        elif action == '用户登录':
            self.login_prompt = True
            self.username_input = ""
        
        elif action == '排行榜':
            self.show_leaderboard()
        
        elif action == '设置':
            self.show_settings()
        
        elif action == '退出游戏':
            return False
        
        return True
    
    def start_game(self):
        """开始游戏"""
        self.show_menu = False
        self.is_running = True
        self.is_paused = False
        self.game_over = False
        self.fail_buffer_active = False
        self.countdown_active = False
        
        # 重置游戏状态
        self.score = 0
        self.level = 1
        self.multiplier = 1.0
        self.elapsed_time = 0
        self.targets = []
        self.notifications = []
        
        # 计时模式
        if self.game_mode == 'timed':
            self.timed_mode_captures = 0
            self.timed_mode_missed = 0
        
        # 清空障碍物和道具
        self.obstacle_system.clear()
        self.powerup_system.powerups = []
        self.powerup_system.active_powerups = {}
        
        # 加载用户设置
        self.load_user_settings()
        
        # 启动倒计时
        self.start_countdown()
        
        self.add_notification("准备开始!", (255, 255, 0))
    
    def handle_keyboard(self, key):
        """处理游戏中键盘输入"""
        key = key & 0xFF
        
        # 登录状态处理
        if self.login_prompt:
            if key == 13:  # 回车
                if self.username_input:
                    # 尝试登录
                    success, msg = self.user_profile.login_user(self.username_input)
                    if not success:
                        # 注册新用户
                        success, msg = self.user_profile.register_user(self.username_input)
                        if success:
                            self.user_profile.login_user(self.username_input)
                    
                    self.add_notification(msg, (0, 255, 0) if success else (0, 0, 255))
                    self.login_prompt = False
                    self.username_input = ""
            
            elif key == 8:  # 退格
                self.username_input = self.username_input[:-1]
            
            elif key == 27:  # ESC
                self.login_prompt = False
                self.username_input = ""
            
            elif 32 <= key <= 126:  # 可打印字符
                if len(self.username_input) < 20:
                    self.username_input += chr(key)
            
            return True
        
        # 失败缓冲期间
        if self.fail_buffer_active:
            if key == ord('r') or key == ord('R'):
                self.fail_buffer_active = False
                self.restart_game()
            return True
        
        # 空格键 - 暂停/继续
        if key == 32:
            if not self.game_over:
                self.is_paused = not self.is_paused
                if self.is_paused:
                    self.add_notification("游戏已暂停", (255, 255, 0))
                    self.sound_manager.play('pause')
                else:
                    self.add_notification("游戏继续", (0, 255, 0))
        
        # R键 - 重新开始
        elif key == ord('r') or key == ord('R'):
            self.restart_game()
        
        # D键 - 切换难度（仅限经典和计时模式）
        elif key == ord('d') or key == ord('D'):
            if self.game_mode != 'adventure':
                self.current_difficulty = (self.current_difficulty + 1) % len(self.difficulty_levels)
                difficulty = self.difficulty_levels[self.current_difficulty]
                self.add_notification(f"难度切换: {difficulty['name']}", (0, 255, 255))
        
        # M键 - 切换主题
        elif key == ord('m') or key == ord('M'):
            themes = self.theme_manager.get_available_themes()
            current_index = themes.index(self.theme_manager.current_theme)
            next_index = (current_index + 1) % len(themes)
            self.theme_manager.get_theme(themes[next_index])
            self.add_notification(f"主题: {themes[next_index]}", (255, 0, 255))
        
        # S键 - 切换音效
        elif key == ord('s') or key == ord('S'):
            enabled = self.sound_manager.toggle()
            self.add_notification(f"音效: {'开启' if enabled else '关闭'}", (255, 255, 255))
        
        # ESC键 - 返回菜单或退出
        elif key == 27:
            if self.is_paused or self.game_over:
                # 返回菜单
                self.return_to_menu()
            else:
                # 暂停游戏
                self.is_paused = True
                self.add_notification("游戏已暂停", (255, 255, 0))
        
        return True
    
    def return_to_menu(self):
        """返回主菜单"""
        self.show_menu = True
        self.is_running = False
        self.is_paused = False
        self.game_over = False
        self.fail_buffer_active = False
        
        # 保存设置
        self.save_current_settings()
        
        # 清空游戏对象
        self.targets = []
        self.obstacle_system.clear()
        self.powerup_system.powerups = []
        self.powerup_system.active_powerups = {}
    
    def restart_game(self):
        """重新开始游戏"""
        self.score = 0
        self.level = 1
        self.multiplier = 1.0
        self.start_time = time.time()
        self.elapsed_time = 0
        self.targets = []
        self.is_paused = False
        self.game_over = False
        self.fail_buffer_active = False
        self.countdown_active = False
        self.notifications = []
        
        # 计时模式
        if self.game_mode == 'timed':
            self.timed_mode_captures = 0
            self.timed_mode_missed = 0
        
        # 闯关模式
        if self.game_mode == 'adventure':
            self.level_system.current_level_index = 0
            self.level = 1
            # 重置主题
            first_level = self.level_system.get_current_level()
            self.theme_manager.get_theme(first_level['theme'])
        
        # 清空障碍物和道具
        self.obstacle_system.clear()
        self.powerup_system.powerups = []
        self.powerup_system.active_powerups = {}
        
        # 启动倒计时
        self.start_countdown()
        
        self.add_notification("游戏重新开始!", (0, 255, 0))
    
    def end_game(self):
        """结束游戏"""
        self.game_over = True
        self.is_running = False
        
        # 计算游戏时长
        game_duration = self.elapsed_time
        
        # 更新用户统计
        if self.user_profile.current_user:
            self.user_profile.update_user_stats(
                score=self.score,
                level=self.level,
                game_mode=self.game_mode,
                duration=game_duration
            )
        
        # 播放游戏结束音效
        self.sound_manager.play('game_over')
        
        # 添加结束提示
        user_high_score = self.user_profile.get_user_high_score()
        if self.score > user_high_score:
            self.add_notification(f"新纪录! {self.score}分", (255, 215, 0))
        else:
            self.add_notification(f"游戏结束! 得分: {self.score}", (0, 0, 255))
    
    def run(self):
        """运行游戏主循环"""
        try:
            # 初始化
            print("=" * 50)
            print("       人脸识别小游戏")
            print("=" * 50)
            
            # 初始化摄像头
            self.initialize_camera()
            
            # 初始化人脸检测器
            self.initialize_face_detector()
            
            # 加载用户设置
            self.load_user_settings()
            
            print("\n游戏初始化完成!")
            print("\n操作说明:")
            print("  - 上下箭头: 菜单选择")
            print("  - 回车键: 确认选择")
            print("  - 空格键: 暂停/继续")
            print("  - R键: 重新开始")
            print("  - D键: 切换难度")
            print("  - M键: 切换主题")
            print("  - S键: 切换音效")
            print("  - ESC键: 返回菜单/退出")
            
            # 创建窗口
            cv2.namedWindow("人脸识别小游戏", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("人脸识别小游戏", self.frame_width, self.frame_height)
            
            # 主循环
            last_spawn_time = time.time()
            
            while True:
                # 读取摄像头帧
                ret, frame = self.cap.read()
                if not ret:
                    print("无法读取摄像头数据")
                    break
                
                # 水平翻转图像（镜像效果）
                frame = cv2.flip(frame, 1)
                
                # 检测人脸（始终进行检测）
                self.detect_face(frame)
                
                if self.show_menu:
                    # 绘制菜单
                    display_frame = self.draw_menu(frame)
                    
                    # 登录输入提示
                    if self.login_prompt:
                        overlay = display_frame.copy()
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        
                        cv2.putText(overlay, "输入用户名:", (self.frame_width // 2 - 100, self.frame_height // 2 - 50),
                                   font, 1, (255, 255, 255), 2)
                        cv2.putText(overlay, self.username_input + "_", (self.frame_width // 2 - 100, self.frame_height // 2),
                                   font, 1.2, (0, 255, 0), 2)
                        cv2.putText(overlay, "回车确认 | ESC取消", (self.frame_width // 2 - 120, self.frame_height // 2 + 50),
                                   font, 0.8, (150, 150, 150), 1)
                        
                        cv2.addWeighted(overlay, 0.9, display_frame, 0.1, 0, display_frame)
                    
                    # 处理菜单键盘输入
                    key = cv2.waitKey(1)
                    if key != -1:
                        if not self.handle_menu_keyboard(key):
                            break
                
                else:
                    # 游戏逻辑
                    if not self.is_paused and not self.game_over and not self.countdown_active and not self.fail_buffer_active:
                        # 生成新目标
                        current_time = time.time()
                        
                        # 确定生成间隔
                        if self.game_mode == 'adventure':
                            level_config = self.level_system.get_current_level()
                            spawn_interval = level_config['spawn_interval']
                            obstacle_chance = level_config['obstacle_chance']
                            powerup_chance = level_config['powerup_chance']
                        else:
                            # 随关卡增加生成频率
                            spawn_interval = max(0.8, 2.0 - self.level * 0.1)
                            obstacle_chance = 0.1 + self.level * 0.02
                            powerup_chance = 0.05 + self.level * 0.01
                        
                        if current_time - last_spawn_time > spawn_interval:
                            self.spawn_target()
                            last_spawn_time = current_time
                            
                            # 可能生成障碍物
                            if random.random() < obstacle_chance:
                                if self.game_mode == 'adventure':
                                    base_speed = level_config['target_speed']
                                else:
                                    difficulty = self.difficulty_levels[self.current_difficulty]
                                    base_speed = difficulty['speed']
                                self.obstacle_system.spawn_obstacle(
                                    self.frame_width, self.frame_height, base_speed
                                )
                            
                            # 可能生成道具
                            if random.random() < powerup_chance:
                                self.powerup_system.spawn_powerup(
                                    self.frame_width, self.frame_height
                                )
                        
                        # 更新目标位置
                        self.update_targets()
                        
                        # 更新障碍物
                        slow_mode = self.powerup_system.is_active('slow')
                        self.obstacle_system.update_obstacles(
                            self.frame_width, self.frame_height, slow_mode
                        )
                        
                        # 更新道具
                        face_center = None
                        if self.face_rect:
                            fx, fy, fw, fh = self.face_rect
                            face_center = (fx + fw // 2, fy + fh // 2)
                        self.powerup_system.update_powerups(
                            self.frame_width, self.frame_height, face_center
                        )
                        
                        # 检测碰撞
                        self.check_collision()
                        
                        # 计时模式：检查时间
                        if self.game_mode == 'timed':
                            elapsed = time.time() - self.start_time
                            if elapsed >= self.timed_mode_duration:
                                self.timed_mode_remaining = 0
                                self.end_game()
                    
                    # 绘制游戏画面
                    display_frame = self.draw_game(frame)
                    
                    # 处理键盘输入
                    key = cv2.waitKey(1)
                    if key != -1:
                        if not self.handle_keyboard(key):
                            break
                
                # 显示画面
                cv2.imshow("人脸识别小游戏", display_frame)
                
                # 检查窗口是否关闭
                if cv2.getWindowProperty("人脸识别小游戏", cv2.WND_PROP_VISIBLE) < 1:
                    break
        
        except Exception as e:
            print(f"游戏错误: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            # 清理资源
            if self.cap is not None:
                self.cap.release()
            cv2.destroyAllWindows()
            
            # 保存设置
            self.save_current_settings()
            
            print("\n游戏已结束，感谢游玩!")


def main():
    """主函数"""
    # 创建并运行游戏
    game = FaceGame()
    game.run()


if __name__ == "__main__":
    main()
