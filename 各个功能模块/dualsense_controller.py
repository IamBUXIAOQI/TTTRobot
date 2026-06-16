import pygame
import sys

class DualSenseController:
    def __init__(self):
        pygame.init()
        pygame.joystick.init()
        
        self.joysticks = []
        self.controller = None
        
        self._initialize_controllers()
    
    def _initialize_controllers(self):
        joystick_count = pygame.joystick.get_count()
        
        if joystick_count == 0:
            print("未检测到游戏手柄，请连接DualSense手柄后重试")
            sys.exit(1)
        
        print(f"检测到 {joystick_count} 个游戏手柄:")
        for i in range(joystick_count):
            joystick = pygame.joystick.Joystick(i)
            joystick.init()
            self.joysticks.append(joystick)
            print(f"  {i}: {joystick.get_name()}")
        
        self.controller = self.joysticks[0]
        print(f"\n已选择手柄: {self.controller.get_name()}")
        self._print_controller_info()
    
    def _print_controller_info(self):
        axes = self.controller.get_numaxes()
        buttons = self.controller.get_numbuttons()
        hats = self.controller.get_numhats()
        
        print(f"轴数量: {axes}")
        print(f"按钮数量: {buttons}")
        print(f"方向键数量: {hats}")
    
    def _get_button_name(self, button_index):
        button_names = {
            0: '× (Cross)',
            1: '○ (Circle)',
            2: '□ (Square)',
            3: '△ (Triangle)',
            4: 'Share',
            5: 'PS',
            6: 'Options',
            7: 'L3 (左摇杆按下)',
            8: 'R3 (右摇杆按下)',
            9: 'L1',
            10: 'R1',
            11: '上',
            12: '下',
            13: '左',
            14: '右',
            15: '触摸板点击',
        }
        return button_names.get(button_index, f'未知按钮 {button_index}')
    
    def run(self):
        print("\n=== DualSense手柄操作监控 ===")
        print("按 PS 键或关闭窗口退出")
        
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                
                elif event.type == pygame.JOYBUTTONDOWN:
                    button_name = self._get_button_name(event.button)
                    print(f"按钮按下: {button_name}")
                
                elif event.type == pygame.JOYBUTTONUP:
                    button_name = self._get_button_name(event.button)
                    print(f"按钮释放: {button_name}")
                
                elif event.type == pygame.JOYAXISMOTION:
                    axis_values = [self.controller.get_axis(i) for i in range(self.controller.get_numaxes())]
                    left_x = axis_values[0]
                    left_y = axis_values[1]
                    right_x = axis_values[2]
                    right_y = axis_values[3]
                    l2 = axis_values[4]
                    r2 = axis_values[5]
                    
                    # 转换为百分比值
                    left_x_pct = abs(left_x) * 100
                    left_y_pct = abs(left_y) * 100
                    right_x_pct = abs(right_x) * 100
                    right_y_pct = abs(right_y) * 100
                    l2_pct = (l2 + 1) / 2 * 100
                    r2_pct = (r2 + 1) / 2 * 100
                    
                    # 只有大于 20% 才输出
                    if left_x_pct > 20 or left_y_pct > 20:
                        print(f"左摇杆：X={left_x:.2f} ({left_x_pct:.0f}%), Y={left_y:.2f} ({left_y_pct:.0f}%)")
                    if right_x_pct > 20 or right_y_pct > 20:
                        print(f"右摇杆：X={right_x:.2f} ({right_x_pct:.0f}%), Y={right_y:.2f} ({right_y_pct:.0f}%)")
                    if l2_pct > 20:
                        print(f"L2 扳机：{l2_pct:.0f}%")
                    if r2_pct > 20:
                        print(f"R2 扳机：{r2_pct:.0f}%")
                
                elif event.type == pygame.JOYHATMOTION:
                    hat_value = self.controller.get_hat(0)
                    direction = ""
                    if hat_value == (0, 1):
                        direction = "上"
                    elif hat_value == (0, -1):
                        direction = "下"
                    elif hat_value == (-1, 0):
                        direction = "左"
                    elif hat_value == (1, 0):
                        direction = "右"
                    elif hat_value == (1, 1):
                        direction = "右上"
                    elif hat_value == (1, -1):
                        direction = "右下"
                    elif hat_value == (-1, 1):
                        direction = "左上"
                    elif hat_value == (-1, -1):
                        direction = "左下"
                    
                    if direction:
                        print(f"方向键: {direction}")
        
        pygame.quit()

if __name__ == "__main__":
    controller = DualSenseController()
    controller.run()