import cv2
import numpy as np
import random
import time
import json
import os
import winsound  # Windows系统声音提示
import threading

class FaceGame:
    def __init__(self):
        # 游戏状态
        self.is_running = False
        self.is_paused = False
        self.game_over = False
        
        # 游戏参数
        self.score = 0
        self.level = 1
        self.multiplier = 1.0
        self.start_time = 0
        self.elapsed_time = 0
        
        # 难度设置
        self.difficulty_levels = [
            {"name": "简单", "speed": 2, "multiplier": 1.0, "level_up_score": 50},
            {"name": "中等", "speed": 4, "multiplier": 1.5, "level_up_score": 100},
            {"name": "困难", "speed": 6, "multiplier": 2.0, "level_up_score": 150}
        ]
        self.current_difficulty = 0
        
        # 背景颜色（按关卡变化）
        self.background_colors = [
            (30, 30, 80),   # 深蓝色
            (30, 80, 30),   # 深绿色
            (80, 30, 30),   # 深红色
            (80, 80, 30),   # 深黄色
            (30, 80, 80),   # 深青色
        ]
        self.current_background = 0
        
        # 目标参数
        self.targets = []
        self.target_radius = 30
        
        # 人脸检测
        self.face_cascade = None
        self.face_rect = None
        
        # 摄像头
        self.cap = None
        self.frame_width = 640
        self.frame_height = 480
        
        # 最高分存储
        self.high_score_file = "high_score.json"
        self.high_score = 0
        
        # 提示信息
        self.notifications = []
        self.notification_duration = 2.0
        
        # 音效播放锁
        self.sound_lock = threading.Lock()
    
    def load_high_score(self):
        """加载历史最高分"""
        if os.path.exists(self.high_score_file):
            try:
                with open(self.high_score_file, 'r') as f:
                    data = json.load(f)
                    self.high_score = data.get('high_score', 0)
            except:
                self.high_score = 0
        else:
            self.high_score = 0
    
    def save_high_score(self):
        """保存最高分"""
        if self.score > self.high_score:
            self.high_score = self.score
            try:
                with open(self.high_score_file, 'w') as f:
                    json.dump({'high_score': self.high_score}, f)
            except:
                pass
    
    def initialize_camera(self):
        """初始化摄像头"""
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise Exception("无法打开摄像头，请检查设备连接")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        
        # 读取一帧以确保摄像头正常工作
        ret, _ = self.cap.read()
        if not ret:
            raise Exception("无法读取摄像头数据")
    
    def load_face_detector(self):
        """加载人脸检测模型"""
        # 尝试使用OpenCV内置的Haar级联分类器
        cascade_paths = [
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',
            cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml',
            cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml'
        ]
        
        for path in cascade_paths:
            self.face_cascade = cv2.CascadeClassifier(path)
            if not self.face_cascade.empty():
                return
        
        raise Exception("无法加载人脸检测模型，请检查OpenCV安装")
    
    def add_notification(self, text, color=(255, 255, 255)):
        """添加提示信息"""
        self.notifications.append({
            'text': text,
            'color': color,
            'start_time': time.time()
        })
    
    def play_sound(self, sound_type):
        """播放音效"""
        def play():
            with self.sound_lock:
                if sound_type == 'score':
                    # 得分音效 - 高音
                    winsound.Beep(1000, 100)
                elif sound_type == 'level_up':
                    # 升级音效 - 连续高音
                    winsound.Beep(800, 100)
                    time.sleep(0.05)
                    winsound.Beep(1000, 100)
                    time.sleep(0.05)
                    winsound.Beep(1200, 200)
                elif sound_type == 'game_over':
                    # 游戏结束音效 - 低音
                    winsound.Beep(400, 300)
                elif sound_type == 'pause':
                    # 暂停音效
                    winsound.Beep(600, 100)
        
        # 在新线程中播放音效，避免阻塞游戏
        sound_thread = threading.Thread(target=play)
        sound_thread.daemon = True
        sound_thread.start()
    
    def spawn_target(self):
        """生成新目标"""
        difficulty = self.difficulty_levels[self.current_difficulty]
        speed = difficulty['speed'] + (self.level - 1) * 0.5
        
        # 在屏幕边缘生成目标
        edge = random.randint(0, 3)  # 0:上, 1:右, 2:下, 3:左
        
        if edge == 0:  # 上
            x = random.randint(self.target_radius, self.frame_width - self.target_radius)
            y = -self.target_radius
            dx = random.uniform(-1, 1) * speed * 0.3
            dy = speed
        elif edge == 1:  # 右
            x = self.frame_width + self.target_radius
            y = random.randint(self.target_radius, self.frame_height - self.target_radius)
            dx = -speed
            dy = random.uniform(-1, 1) * speed * 0.3
        elif edge == 2:  # 下
            x = random.randint(self.target_radius, self.frame_width - self.target_radius)
            y = self.frame_height + self.target_radius
            dx = random.uniform(-1, 1) * speed * 0.3
            dy = -speed
        else:  # 左
            x = -self.target_radius
            y = random.randint(self.target_radius, self.frame_height - self.target_radius)
            dx = speed
            dy = random.uniform(-1, 1) * speed * 0.3
        
        # 随机目标类型
        target_type = random.choice(['normal', 'bonus', 'speed'])
        color = (0, 255, 0)  # 绿色 - 普通
        points = 10
        
        if target_type == 'bonus':
            color = (0, 255, 255)  # 黄色 - 奖励
            points = 25
        elif target_type == 'speed':
            color = (255, 0, 0)  # 蓝色 - 速度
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
        for target in self.targets[:]:
            target['x'] += target['dx']
            target['y'] += target['dy']
            
            # 移除超出屏幕的目标
            if (target['x'] < -target['radius'] * 2 or 
                target['x'] > self.frame_width + target['radius'] * 2 or
                target['y'] < -target['radius'] * 2 or 
                target['y'] > self.frame_height + target['radius'] * 2):
                self.targets.remove(target)
    
    def check_collision(self):
        """检测碰撞"""
        if self.face_rect is None:
            return
        
        fx, fy, fw, fh = self.face_rect
        face_center_x = fx + fw // 2
        face_center_y = fy + fh // 2
        
        for target in self.targets[:]:
            # 计算人脸中心与目标中心的距离
            distance = np.sqrt(
                (face_center_x - target['x']) ** 2 + 
                (face_center_y - target['y']) ** 2
            )
            
            # 碰撞检测（考虑人脸区域和目标半径）
            collision_distance = min(fw, fh) // 2 + target['radius'] * 0.7
            
            if distance < collision_distance:
                # 计算得分
                difficulty = self.difficulty_levels[self.current_difficulty]
                points = int(target['points'] * difficulty['multiplier'] * self.multiplier)
                self.score += points
                
                # 播放得分音效
                self.play_sound('score')
                
                # 添加提示
                self.add_notification(f"+{points}分!", (0, 255, 0))
                
                # 移除目标
                self.targets.remove(target)
                
                # 检查关卡升级
                self.check_level_up()
    
    def check_level_up(self):
        """检查关卡升级"""
        difficulty = self.difficulty_levels[self.current_difficulty]
        level_up_score = difficulty['level_up_score'] * self.level
        
        if self.score >= level_up_score:
            self.level += 1
            self.multiplier = 1.0 + (self.level - 1) * 0.2
            
            # 切换背景颜色
            self.current_background = (self.current_background + 1) % len(self.background_colors)
            
            # 播放升级音效
            self.play_sound('level_up')
            
            # 添加升级提示
            self.add_notification(f"升级! 关卡 {self.level}", (255, 255, 0))
    
    def detect_face(self, frame):
        """检测人脸"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 人脸检测
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )
        
        if len(faces) > 0:
            # 取最大的人脸
            self.face_rect = max(faces, key=lambda rect: rect[2] * rect[3])
        else:
            self.face_rect = None
    
    def draw_game(self, frame):
        """绘制游戏画面"""
        # 获取背景颜色
        bg_color = self.background_colors[self.current_background]
        
        # 创建背景
        background = np.full(frame.shape, bg_color, dtype=np.uint8)
        
        # 将摄像头画面与背景混合
        alpha = 0.7
        cv2.addWeighted(background, alpha, frame, 1 - alpha, 0, frame)
        
        # 绘制人脸矩形
        if self.face_rect is not None:
            x, y, w, h = self.face_rect
            
            # 绘制人脸框
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # 绘制人脸中心点
            center_x = x + w // 2
            center_y = y + h // 2
            cv2.circle(frame, (center_x, center_y), 5, (0, 255, 0), -1)
            
            # 绘制碰撞检测区域（虚线圆）
            radius = min(w, h) // 2
            cv2.circle(frame, (center_x, center_y), radius, (0, 255, 0), 1, cv2.LINE_AA)
        
        # 绘制目标
        for target in self.targets:
            # 绘制目标圆
            cv2.circle(frame, (int(target['x']), int(target['y'])), 
                       target['radius'], target['color'], -1)
            
            # 绘制目标边框
            cv2.circle(frame, (int(target['x']), int(target['y'])), 
                       target['radius'], (255, 255, 255), 2)
            
            # 绘制目标类型标记
            if target['type'] == 'bonus':
                # 星形标记
                cv2.putText(frame, "*", (int(target['x']) - 5, int(target['y']) + 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            elif target['type'] == 'speed':
                # 闪电标记
                cv2.putText(frame, "S", (int(target['x']) - 5, int(target['y']) + 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # 绘制UI
        self.draw_ui(frame)
        
        # 绘制提示信息
        self.draw_notifications(frame)
        
        # 绘制暂停界面
        if self.is_paused:
            overlay = frame.copy()
            cv2.putText(overlay, "暂停中", (self.frame_width // 2 - 80, self.frame_height // 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
            cv2.putText(overlay, "按空格键继续", (self.frame_width // 2 - 120, self.frame_height // 2 + 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # 绘制游戏结束界面
        if self.game_over:
            overlay = frame.copy()
            cv2.putText(overlay, "游戏结束!", (self.frame_width // 2 - 120, self.frame_height // 2 - 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
            cv2.putText(overlay, f"最终得分: {self.score}", (self.frame_width // 2 - 100, self.frame_height // 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(overlay, f"最高记录: {self.high_score}", (self.frame_width // 2 - 100, self.frame_height // 2 + 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            cv2.putText(overlay, "按R键重新开始", (self.frame_width // 2 - 120, self.frame_height // 2 + 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
        return frame
    
    def draw_ui(self, frame):
        """绘制UI元素"""
        # 计算游戏时间
        if self.is_running and not self.is_paused and not self.game_over:
            self.elapsed_time = time.time() - self.start_time
        
        minutes = int(self.elapsed_time // 60)
        seconds = int(self.elapsed_time % 60)
        time_str = f"{minutes:02d}:{seconds:02d}"
        
        # 游戏状态信息
        difficulty = self.difficulty_levels[self.current_difficulty]
        
        # 绘制信息面板背景
        panel_height = 100
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.frame_width, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # 绘制信息文本
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        
        # 左上角 - 得分
        cv2.putText(frame, f"得分: {self.score}", (20, 35), font, font_scale, (255, 255, 255), thickness)
        
        # 中上角 - 关卡和倍率
        cv2.putText(frame, f"关卡: {self.level}", (self.frame_width // 2 - 80, 35), font, font_scale, (255, 255, 0), thickness)
        cv2.putText(frame, f"倍率: x{self.multiplier:.1f}", (self.frame_width // 2 - 80, 65), font, font_scale, (255, 255, 0), thickness)
        
        # 右上角 - 时间和难度
        cv2.putText(frame, f"时间: {time_str}", (self.frame_width - 150, 35), font, font_scale, (255, 255, 255), thickness)
        cv2.putText(frame, f"难度: {difficulty['name']}", (self.frame_width - 150, 65), font, font_scale, (0, 255, 255), thickness)
        
        # 底部 - 最高分
        cv2.putText(frame, f"最高记录: {self.high_score}", (20, 90), font, font_scale, (255, 215, 0), thickness)
    
    def draw_notifications(self, frame):
        """绘制提示信息"""
        current_time = time.time()
        y_offset = 120
        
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
    
    def handle_keyboard(self, key):
        """处理键盘输入"""
        key = key & 0xFF
        
        # 空格键 - 暂停/继续
        if key == 32:
            if not self.game_over:
                self.is_paused = not self.is_paused
                if self.is_paused:
                    self.add_notification("游戏已暂停", (255, 255, 0))
                    self.play_sound('pause')
                else:
                    self.add_notification("游戏继续", (0, 255, 0))
        
        # R键 - 重新开始
        elif key == ord('r') or key == ord('R'):
            self.restart_game()
        
        # D键 - 切换难度
        elif key == ord('d') or key == ord('D'):
            self.current_difficulty = (self.current_difficulty + 1) % len(self.difficulty_levels)
            difficulty = self.difficulty_levels[self.current_difficulty]
            self.add_notification(f"难度切换: {difficulty['name']}", (0, 255, 255))
        
        # ESC键 - 退出
        elif key == 27:
            self.end_game()
            return False
        
        return True
    
    def restart_game(self):
        """重新开始游戏"""
        self.score = 0
        self.level = 1
        self.multiplier = 1.0
        self.start_time = time.time()
        self.elapsed_time = 0
        self.targets = []
        self.current_background = 0
        self.is_paused = False
        self.game_over = False
        self.notifications = []
        
        self.add_notification("游戏开始!", (0, 255, 0))
    
    def end_game(self):
        """结束游戏"""
        self.game_over = True
        self.is_running = False
        
        # 保存最高分
        self.save_high_score()
        
        # 播放游戏结束音效
        self.play_sound('game_over')
        
        # 添加结束提示
        if self.score > self.high_score:
            self.add_notification(f"新纪录! {self.score}分", (255, 215, 0))
        else:
            self.add_notification(f"游戏结束! 得分: {self.score}", (0, 0, 255))
    
    def run(self):
        """运行游戏主循环"""
        try:
            # 初始化
            print("正在初始化游戏...")
            self.load_high_score()
            self.load_face_detector()
            self.initialize_camera()
            
            print(f"历史最高分: {self.high_score}")
            print("游戏初始化完成!")
            print("\n操作说明:")
            print("  - 移动脸部控制捕捉区域")
            print("  - 空格键: 暂停/继续")
            print("  - R键: 重新开始")
            print("  - D键: 切换难度")
            print("  - ESC键: 退出游戏")
            
            # 创建窗口
            cv2.namedWindow("人脸识别小游戏", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("人脸识别小游戏", self.frame_width, self.frame_height)
            
            # 开始游戏
            self.is_running = True
            self.start_time = time.time()
            self.add_notification("游戏开始! 移动脸部捕捉目标!", (0, 255, 0))
            
            # 目标生成计时器
            last_spawn_time = time.time()
            spawn_interval = 2.0  # 初始生成间隔
            
            # 主循环
            while True:
                # 读取摄像头帧
                ret, frame = self.cap.read()
                if not ret:
                    print("无法读取摄像头数据")
                    break
                
                # 水平翻转图像（镜像效果）
                frame = cv2.flip(frame, 1)
                
                # 检测人脸
                self.detect_face(frame)
                
                # 游戏逻辑（非暂停状态）
                if not self.is_paused and not self.game_over:
                    # 生成新目标
                    current_time = time.time()
                    if current_time - last_spawn_time > spawn_interval:
                        self.spawn_target()
                        last_spawn_time = current_time
                        
                        # 随关卡增加生成频率
                        spawn_interval = max(0.8, 2.0 - self.level * 0.1)
                    
                    # 更新目标位置
                    self.update_targets()
                    
                    # 检测碰撞
                    self.check_collision()
                
                # 绘制游戏画面
                display_frame = self.draw_game(frame)
                
                # 显示画面
                cv2.imshow("人脸识别小游戏", display_frame)
                
                # 处理键盘输入
                key = cv2.waitKey(1)
                if key != -1:
                    if not self.handle_keyboard(key):
                        break
                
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
            
            # 保存最高分
            if self.score > 0:
                self.save_high_score()
                print(f"\n游戏结束! 最终得分: {self.score}")
                print(f"最高记录: {self.high_score}")


def main():
    """主函数"""
    print("=" * 50)
    print("       人脸识别小游戏")
    print("=" * 50)
    print("\n游戏说明:")
    print("  通过移动脸部控制捕捉区域")
    print("  绿色目标: 10分")
    print("  黄色目标: 25分 (奖励目标)")
    print("  蓝色目标: 15分 (高速目标)")
    print("\n操作方式:")
    print("  空格键: 暂停/继续")
    print("  R键: 重新开始")
    print("  D键: 切换难度 (简单/中等/困难)")
    print("  ESC键: 退出游戏")
    print("=" * 50)
    print("\n正在启动游戏...")
    
    # 创建并运行游戏
    game = FaceGame()
    game.run()


if __name__ == "__main__":
    main()
