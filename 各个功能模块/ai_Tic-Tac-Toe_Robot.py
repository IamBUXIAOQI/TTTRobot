import tkinter as tk
import numpy as np

# -------------------------- AI 核心逻辑 --------------------------
def check_winner(board, player):
    for i in range(3):
        if all(board[i][j] == player for j in range(3)):
            return True
        if all(board[j][i] == player for j in range(3)):
            return True
    if board[0][0] == board[1][1] == board[2][2] == player:
        return True
    if board[0][2] == board[1][1] == board[2][0] == player:
        return True
    return False

def get_best_move(board, player):
    opponent = 2 if player == 1 else 1
    empty = [(r, c) for r in range(3) for c in range(3) if board[r][c] == 0]
    if not empty:
        return None

    # 1. 自己直接赢
    for r, c in empty:
        board[r][c] = player
        if check_winner(board, player):
            board[r][c] = 0
            return (r, c)
        board[r][c] = 0

    # 2. 防守对手
    for r, c in empty:
        board[r][c] = opponent
        if check_winner(board, opponent):
            board[r][c] = 0
            return (r, c)
        board[r][c] = 0

    # 3. 中心 > 角落 > 边
    if (1, 1) in empty:
        return (1, 1)
    corners = [(0,0), (0,2), (2,0), (2,2)]
    for pos in corners:
        if pos in empty:
            return pos
    edges = [(0,1), (1,0), (1,2), (2,1)]
    for pos in edges:
        if pos in empty:
            return pos
    return empty[0]

# -------------------------- Tkinter 可视化界面 --------------------------
class TicTacToeApp:
    def __init__(self, root):
        self.root = root
        self.root.title("井字棋 AI 决策 | 手动输入棋局")
        self.root.geometry("500x650")

        self.board = np.zeros((3,3), dtype=int)
        self.ai_pos = None

        self.init_ui()

    def init_ui(self):
        # 标题
        tk.Label(self.root, text="井字棋 AI 下一步计算", font=("微软雅黑",16,"bold")).pack(pady=10)

        # 输入提示
        tk.Label(self.root, text="规则：0空  1=X  2=O", font=("微软雅黑",10)).pack()

        # 棋局输入框
        self.input_text = tk.Text(self.root, width=40, height=6, font=("Consolas",11))
        self.input_text.pack(pady=5)
        self.input_text.insert("end",
"""0 0 0
0 0 0
0 0 0""")

        # AI棋子选择
        frame_sel = tk.Frame(self.root)
        frame_sel.pack(pady=5)
        tk.Label(frame_sel, text="AI棋子：").grid(row=0,column=0)
        self.ai_player = tk.IntVar(value=1)
        tk.Radiobutton(frame_sel, text="1 (X)", variable=self.ai_player, value=1).grid(row=0,column=1)
        tk.Radiobutton(frame_sel, text="2 (O)", variable=self.ai_player, value=2).grid(row=0,column=2)

        # 功能按钮
        frame_btn = tk.Frame(self.root)
        frame_btn.pack(pady=8)
        tk.Button(frame_btn, text="载入棋局并计算AI落子", command=self.load_board,
                  bg="#409eff", fg="white", font=("微软雅黑",10)).grid(row=0,column=0,padx=10)
        tk.Button(frame_btn, text="清空棋盘", command=self.clear_all).grid(row=0,column=1,padx=10)

        # 状态信息
        self.info_label = tk.Label(self.root, text="请输入3*3棋局，点击载入", fg="#666")
        self.info_label.pack(pady=5)

        # 棋盘显示
        self.board_frame = tk.Frame(self.root)
        self.board_frame.pack()
        self.btns = [[None]*3 for _ in range(3)]
        for r in range(3):
            for c in range(3):
                btn = tk.Button(self.board_frame, text="", width=6, height=3,
                                font=("Arial",20,"bold"), bg="#f5f5f5")
                btn.grid(row=r, column=c, padx=3, pady=3)
                self.btns[r][c] = btn

    def parse_board(self):
        """解析输入框文本为3x3数组"""
        try:
            lines = self.input_text.get("1.0", tk.END).strip().splitlines()
            mat = []
            for line in lines[:3]:
                row = [int(x) for x in line.strip().split()]
                mat.append(row)
            if len(mat)!=3 or any(len(r)!=3 for r in mat):
                return None
            return np.array(mat, dtype=int)
        except:
            return None

    def load_board(self):
        # 读取输入棋局
        new_board = self.parse_board()
        if new_board is None:
            self.info_label.config(text="❌ 棋局格式错误！请输入3行，每行3个数字", fg="red")
            return
        self.board = new_board
        player = self.ai_player.get()
        # 计算AI位置
        self.ai_pos = get_best_move(self.board.copy(), player)
        # 刷新界面
        self.refresh_board()
        if self.ai_pos:
            r,c = self.ai_pos
            self.info_label.config(text=f"✅ AI下一步：第{r+1}行 第{c+1}列", fg="green")
        else:
            self.info_label.config(text="⚠️ 棋盘已满，无落子位置", fg="#ff8800")

    def refresh_board(self):
        """刷新棋盘UI，AI落子位置标黄色高亮"""
        for r in range(3):
            for c in range(3):
                val = self.board[r][c]
                btn = self.btns[r][c]
                # 高亮AI下一步
                if self.ai_pos and (r,c) == self.ai_pos:
                    btn.config(bg="#fff280")
                else:
                    btn.config(bg="#f5f5f5")
                if val == 1:
                    btn.config(text="X", fg="#0066cc")
                elif val == 2:
                    btn.config(text="O", fg="#e53935")
                else:
                    btn.config(text="")

    def clear_all(self):
        self.board = np.zeros((3,3),dtype=int)
        self.ai_pos = None
        self.input_text.delete("1.0", tk.END)
        self.input_text.insert("end","0 0 0\n0 0 0\n0 0 0")
        self.info_label.config(text="已清空，请重新输入棋局", fg="#666")
        self.refresh_board()

if __name__ == "__main__":
    root = tk.Tk()
    app = TicTacToeApp(root)
    root.mainloop()