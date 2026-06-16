import tkinter as tk
from tkinter import ttk, scrolledtext
import serial
import serial.tools.list_ports
import threading
import time

# ===================== 全局配置 =====================
BAUD_RATE_LIST = [9600, 19200, 38400, 57600, 115200]
DEFAULT_BAUD = 115200 #随便填好像不影响
SERIAL_TIMEOUT = 0.1

class MotorControlApp:
    # 初始化应用
    def __init__(self, root):
        self.root = root
        self.root.title("双轴步进电机控制")
        self.root.geometry("700x850")
        self.root.resizable(True, True)

        # 串口相关
        self.ser = None
        self.serial_thread = None
        self.running = False

        # 电机状态
        self.motor_status = {
            'X': {'connected': False, 'dir': '-', 'speed': 0, 'angle': 0, 'enabled': False, 'running': False, 'homing': False},
            'Y': {'connected': False, 'dir': '-', 'speed': 0, 'angle': 0, 'enabled': False, 'running': False, 'homing': False}
        }

        # 构建界面
        self._build_ui()
        # 刷新端口列表
        self.refresh_ports()

    # ===================== 界面构建 =====================
    def _build_ui(self):
        # 1. 连接区
        self.frame_connect = ttk.LabelFrame(self.root, text="连接区", padding=(10, 5, 10, 5))
        self.frame_connect.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(self.frame_connect, text="端口:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=5)
        self.cb_port = ttk.Combobox(self.frame_connect, width=15, state="readonly")
        self.cb_port.grid(row=1, column=1, padx=5, pady=5)

        ttk.Label(self.frame_connect, text="波特率:").grid(row=1, column=2, sticky=tk.W, padx=5, pady=5)
        self.cb_baud = ttk.Combobox(self.frame_connect, width=12, state="readonly", values=BAUD_RATE_LIST)
        self.cb_baud.set(DEFAULT_BAUD)
        self.cb_baud.grid(row=1, column=3, padx=5, pady=5)

        self.btn_refresh = ttk.Button(self.frame_connect, text="刷新端口", command=self.refresh_ports)
        self.btn_refresh.grid(row=1, column=4, padx=5, pady=5)

        self.btn_open = ttk.Button(self.frame_connect, text="打开串口", command=self.toggle_serial)
        self.btn_open.grid(row=1, column=5, padx=5, pady=5)

        # 2. 双轴控制区
        self.frame_control = ttk.LabelFrame(self.root, text="双轴控制区", padding=(10, 5, 10, 5))
        self.frame_control.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # X轴控制
        self.frame_x = ttk.LabelFrame(self.frame_control, text="X轴电机控制", padding=(10, 5, 10, 5))
        self.frame_x.grid(row=0, column=0, sticky=tk.NSEW, padx=5, pady=5)
        self._build_motor_frame(self.frame_x, 'X')

        # Y轴控制
        self.frame_y = ttk.LabelFrame(self.frame_control, text="Y轴电机控制", padding=(10, 5, 10, 5))
        self.frame_y.grid(row=0, column=1, sticky=tk.NSEW, padx=5, pady=5)
        self._build_motor_frame(self.frame_y, 'Y')

        # 让两列等宽
        self.frame_control.columnconfigure(0, weight=1)
        self.frame_control.columnconfigure(1, weight=1)

        # 3. 运行控制区（全局）
        self.frame_run = ttk.LabelFrame(self.root, text="全局运行控制", padding=(10, 5, 10, 5))
        self.frame_run.pack(fill=tk.X, padx=10, pady=5)

        # 全局按钮
        self.btn_enable_all = tk.Button(self.frame_run, text="全部使能 (E#)", bg="#f0f0f0", font=("微软雅黑", 10), command=self.enable_all)
        self.btn_enable_all.grid(row=1, column=0, padx=10, pady=5)

        self.btn_disable_all = tk.Button(self.frame_run, text="全部失能 (L#)", bg="#f0f0f0", font=("微软雅黑", 10), command=self.disable_all)
        self.btn_disable_all.grid(row=1, column=1, padx=10, pady=5)

        self.btn_start_all = tk.Button(self.frame_run, text="全部启动 (S#)", bg="#90EE90", font=("微软雅黑", 10, "bold"), command=self.start_all)
        self.btn_start_all.grid(row=1, column=2, padx=10, pady=5)

        self.btn_stop_all = tk.Button(self.frame_run, text="全部停止 (T#)", bg="#FF6347", font=("微软雅黑", 10, "bold"), command=self.stop_all)
        self.btn_stop_all.grid(row=1, column=3, padx=10, pady=5)

        # ===================== 全局回零按钮（新增） =====================
        self.btn_home_all = tk.Button(self.frame_run, text="全部回零 (HX+HY#)", bg="#1E90FF", fg="white", font=("微软雅黑", 10, "bold"), command=self.home_all)
        self.btn_home_all.grid(row=1, column=4, padx=10, pady=5)

        # 4. 状态与日志区
        self.frame_status = ttk.LabelFrame(self.root, text="状态与日志区", padding=(10, 5, 10, 5))
        self.frame_status.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # 状态显示
        ttk.Label(self.frame_status, text="当前状态:", font=("微软雅黑", 10, "bold")).grid(row=0, column=0, sticky=tk.W, pady=5)
        self.label_status = tk.Label(self.frame_status, text="未连接 | X轴: 未使能 | Y轴: 未使能", 
                                     font=("微软雅黑", 10), fg="blue")
        self.label_status.grid(row=0, column=1, sticky=tk.W, padx=10, pady=5)

        # 日志区
        self.log_text = scrolledtext.ScrolledText(self.frame_status, width=80, height=8, font=("Consolas", 9))
        self.log_text.grid(row=2, column=0, columnspan=2, sticky=tk.NSEW, padx=5, pady=5)
        self.frame_status.columnconfigure(1, weight=1)
        self.frame_status.rowconfigure(2, weight=1)

        self.btn_clear_log = ttk.Button(self.frame_status, text="清空日志", command=self.clear_log)
        self.btn_clear_log.grid(row=3, column=0, columnspan=2, pady=5)

    def _build_motor_frame(self, parent, motor_id):
        """构建单个电机的控制界面"""
        # 方向控制
        ttk.Label(parent, text="方向控制:", font=("微软雅黑", 9, "bold")).grid(row=0, column=0, sticky=tk.W, pady=5)
        
        btn_fwd = tk.Button(parent, text=f"正转 (F{motor_id}#)", bg="#f0f0f0", font=("微软雅黑", 9),
                           command=lambda: self.send_cmd(f"F{motor_id}#"))
        btn_fwd.grid(row=1, column=0, padx=5, pady=5)

        btn_rev = tk.Button(parent, text=f"反转 (B{motor_id}#)", bg="#f0f0f0", font=("微软雅黑", 9),
                           command=lambda: self.send_cmd(f"B{motor_id}#"))
        btn_rev.grid(row=1, column=1, padx=5, pady=5)

        # 转速设置
        ttk.Label(parent, text="转速设置 (0-1000):", font=("微软雅黑", 9, "bold")).grid(row=2, column=0, sticky=tk.W, pady=5)
        
        entry_speed = ttk.Entry(parent, width=10, font=("微软雅黑", 9))
        entry_speed.insert(0, "400")
        entry_speed.grid(row=3, column=0, padx=5, pady=5)
        setattr(self, f"entry_speed_{motor_id}", entry_speed)

        btn_speed = tk.Button(parent, text=f"设转速 (V{motor_id})", bg="#f0f0f0", font=("微软雅黑", 9),
                             command=lambda: self.set_speed(motor_id))
        btn_speed.grid(row=3, column=1, padx=5, pady=5)

        # 角度设置（预留，可后续扩展）
        ttk.Label(parent, text="角度设置 (度):", font=("微软雅黑", 9, "bold")).grid(row=4, column=0, sticky=tk.W, pady=5)
        
        entry_angle = ttk.Entry(parent, width=10, font=("微软雅黑", 9))
        entry_angle.insert(0, "90")
        entry_angle.grid(row=5, column=0, padx=5, pady=5)
        setattr(self, f"entry_angle_{motor_id}", entry_angle)

        btn_angle = tk.Button(parent, text=f"设角度 (A{motor_id})", bg="#f0f0f0", font=("微软雅黑", 9),
                             command=lambda: self.set_angle(motor_id))
        btn_angle.grid(row=5, column=1, padx=5, pady=5)

        # 单轴运行控制
        ttk.Label(parent, text="单轴运行控制:", font=("微软雅黑", 9, "bold")).grid(row=6, column=0, sticky=tk.W, pady=5)
        
        btn_en = tk.Button(parent, text=f"使能 (E{motor_id}#)", bg="#f0f0f0", font=("微软雅黑", 9),
                          command=lambda: self.send_cmd(f"E{motor_id}#"))
        btn_en.grid(row=7, column=0, padx=5, pady=5)

        btn_dis = tk.Button(parent, text=f"失能 (L{motor_id}#)", bg="#f0f0f0", font=("微软雅黑", 9),
                           command=lambda: self.send_cmd(f"L{motor_id}#"))
        btn_dis.grid(row=7, column=1, padx=5, pady=5)

        btn_start = tk.Button(parent, text=f"启动 (S{motor_id}#)", bg="#90EE90", font=("微软雅黑", 9, "bold"),
                             command=lambda: self.send_cmd(f"S{motor_id}#"))
        btn_start.grid(row=8, column=0, padx=10, pady=5)

        btn_stop = tk.Button(parent, text=f"停止 (T{motor_id}#)", bg="#FF6347", font=("微软雅黑", 9, "bold"),
                            command=lambda: self.send_cmd(f"T{motor_id}#"))
        btn_stop.grid(row=8, column=1, padx=10, pady=5)

        # ===================== 回零按钮（新增） =====================
        btn_home = tk.Button(parent, text=f"回零 (H{motor_id}#)", bg="#1E90FF", fg="white", font=("微软雅黑", 9, "bold"),
                            command=lambda: self.home_single(motor_id))
        btn_home.grid(row=9, column=0, columnspan=2, padx=5, pady=8, sticky=tk.NSEW)

        # 单轴状态显示
        label_status = tk.Label(parent, text=f"状态: 未连接 | 方向: - | 速度: - | 回零: 否",
                               font=("微软雅黑", 9), fg="green")
        label_status.grid(row=10, column=0, columnspan=2, sticky=tk.W, pady=10)
        setattr(self, f"label_status_{motor_id}", label_status)

    # ===================== 串口操作 =====================
    def refresh_ports(self):
        """刷新串口列表"""
        ports = [port.device for port in serial.tools.list_ports.comports()]
        self.cb_port['values'] = ports
        if ports:
            self.cb_port.set(ports[0])
        self.log(f"已刷新串口列表，共 {len(ports)} 个端口")

    def toggle_serial(self):
        """打开/关闭串口"""
        if self.ser is None or not self.ser.is_open:
            # 打开串口
            port = self.cb_port.get()
            baud = int(self.cb_baud.get())
            if not port:
                self.log("错误: 请选择串口端口")
                return
            try:
                self.ser = serial.Serial(port, baud, timeout=SERIAL_TIMEOUT)
                self.running = True
                self.serial_thread = threading.Thread(target=self.serial_read_thread, daemon=True)
                self.serial_thread.start()
                self.btn_open['text'] = "关闭串口"
                self.motor_status['X']['connected'] = True
                self.motor_status['Y']['connected'] = True
                self.update_status()
                self.log(f"成功打开串口 {port}，波特率 {baud}")
            except Exception as e:
                self.log(f"打开串口失败: {str(e)}")
        else:
            # 关闭串口
            self.running = False
            if self.serial_thread:
                self.serial_thread.join(timeout=1)
            self.ser.close()
            self.ser = None
            self.btn_open['text'] = "打开串口"
            self.motor_status['X']['connected'] = False
            self.motor_status['Y']['connected'] = False
            self.update_status()
            self.log("串口已关闭")

    def serial_read_thread(self):
        """串口接收线程"""
        while self.running and self.ser and self.ser.is_open:
            try:
                if self.ser.in_waiting > 0:
                    data = self.ser.read_all().decode('utf-8', errors='ignore')
                    if data:
                        self.log(f"[接收] {data.strip()}")

                        # 处理回零完成
                        if "X_HOME_OK" in data:
                            self.motor_status['X']['homing'] = False
                            self.motor_status['X']['enabled'] = False
                            self.motor_status['X']['running'] = False
                            self.root.after(0, self.update_status)
                        if "Y_HOME_OK" in data:
                            self.motor_status['Y']['homing'] = False
                            self.motor_status['Y']['enabled'] = False
                            self.motor_status['Y']['running'] = False
                            self.root.after(0, self.update_status)

                        # 处理限位反向
                        if "X_LIMIT_REVERSE" in data:
                            self.motor_status['X']['dir'] = "反向"
                            self.root.after(0, self.update_status)
                        if "Y_LIMIT_REVERSE" in data:
                            self.motor_status['Y']['dir'] = "反向"
                            self.root.after(0, self.update_status)

                        if "OK" in data:
                            self.root.after(0, self.update_status)
            except Exception as e:
                self.log(f"串口接收错误: {str(e)}")
                break
            time.sleep(0.01)


    def send_cmd(self, cmd):
        """发送串口指令（适配防粘包解析，简化延时）"""
        if not self.ser or not self.ser.is_open:
            self.log("错误: 串口未打开，无法发送指令")
            return
        try:
            # 处理方向指令：正转F / 反转B
            if cmd.startswith(('F', 'B')):
                motor = cmd[1]
                # 1. 停止电机
                self.ser.write(f"T{motor}#".encode())
                self.log(f"[发送] T{motor}#")
                time.sleep(0.01)  # 仅留短延时，防USB瞬时拥堵
                # 2. 发送方向指令
                self.ser.write(cmd.encode())
                self.log(f"[发送] {cmd}")
                time.sleep(0.01)
                # 3. 重启电机
                self.ser.write(f"S{motor}#".encode())
                self.log(f"[发送] S{motor}#")
                # 更新界面状态
                self.motor_status[motor]['dir'] = '正转' if cmd.startswith('F') else '反转'
                self.motor_status[motor]['running'] = True
            # 其他指令正常发送
            else:
                self.ser.write(cmd.encode())
                self.log(f"[发送] {cmd}")
                # 状态更新
                if cmd.startswith('E'):
                    self.motor_status[cmd[1]]['enabled'] = True
                elif cmd.startswith('L'):
                    self.motor_status[cmd[1]]['enabled'] = False
                elif cmd.startswith('S'):
                    self.motor_status[cmd[1]]['running'] = True
                elif cmd.startswith('T'):
                    self.motor_status[cmd[1]]['running'] = False
                elif cmd.startswith('V'):
                    self.motor_status[cmd[1]]['speed'] = int(cmd[2:-1])
                elif cmd.startswith('H'):
                    self.motor_status[cmd[1]]['homing'] = True
                    self.motor_status[cmd[1]]['dir'] = "回零中"
            self.update_status()
        except Exception as e:
            self.log(f"发送指令失败: {str(e)}")

    # ===================== 电机控制逻辑 =====================
    def set_speed(self, motor_id):
        """设置电机转速"""
        try:
            speed = int(getattr(self, f"entry_speed_{motor_id}").get())
            if 0 <= speed <= 1000:
                self.send_cmd(f"V{motor_id}{speed}#")
            else:
                self.log(f"错误: {motor_id}轴转速必须在0-1000之间")
        except ValueError:
            self.log(f"错误: {motor_id}轴转速输入无效，请输入数字")

    def set_angle(self, motor_id):
        """设置电机角度（预留接口，可后续扩展）"""
        try:
            angle = int(getattr(self, f"entry_angle_{motor_id}").get())
            self.log(f"预留角度设置接口，{motor_id}轴角度设置: {angle}度")
        except ValueError:
            self.log(f"错误: {motor_id}轴角度输入无效，请输入数字")

    # ===================== 回零功能（新增） =====================
    def home_single(self, motor_id):
        """单轴回零"""
        self.send_cmd(f"H{motor_id}#")

    def home_all(self):
        """全部回零"""
        self.send_cmd("HX#")
        time.sleep(0.05)
        self.send_cmd("HY#")

    def enable_all(self):
        """全部使能"""
        self.send_cmd("PU#")
        #self.send_cmd("EX#")
        #time.sleep(0.05)
        #self.send_cmd("EY#")

    def disable_all(self):
        """全部失能"""
        self.send_cmd("PD#")
        # self.send_cmd("LX#")
        # time.sleep(0.05)
        # self.send_cmd("LY#")

    def start_all(self):
        """全部启动"""
        self.send_cmd("SX#")
        time.sleep(0.05)
        self.send_cmd("SY#")

    def stop_all(self):
        """全部停止"""
        self.send_cmd("TX#")
        time.sleep(0.05)
        self.send_cmd("TY#")

    # ===================== 状态与日志 =====================
    def update_status(self):
        """更新界面状态显示"""
        # 更新单轴状态
        for motor in ['X', 'Y']:
            status = self.motor_status[motor]
            text = (f"状态: {'已连接' if status['connected'] else '未连接'} | "
                    f"使能: {'是' if status['enabled'] else '否'} | "
                    f"运行: {'是' if status['running'] else '否'} | "
                    f"方向: {status['dir']} | 速度: {status['speed']} | 回零: {'是' if status['homing'] else '否'}")
            getattr(self, f"label_status_{motor}")['text'] = text

        # 更新全局状态
        x_status = "已使能" if self.motor_status['X']['enabled'] else "未使能"
        y_status = "已使能" if self.motor_status['Y']['enabled'] else "未使能"
        conn_status = "已连接" if (self.ser and self.ser.is_open) else "未连接"
        self.label_status['text'] = f"{conn_status} | X轴: {x_status} | Y轴: {y_status}"

    def log(self, msg):
        """添加日志"""
        timestamp = time.strftime("%H:%M:%S", time.localtime())
        self.log_text.insert(tk.END, f"[{timestamp}] {msg}\n")
        self.log_text.see(tk.END)

    def clear_log(self):
        """清空日志"""
        self.log_text.delete(1.0, tk.END)

# ===================== 主程序入口 =====================
if __name__ == "__main__":
    root = tk.Tk()
    app = MotorControlApp(root)
    root.mainloop()