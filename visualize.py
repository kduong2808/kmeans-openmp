"""Animate actual C++ Lloyd iterations using only Python's standard library."""
import argparse
import json
import math
from pathlib import Path
import queue
import subprocess
import threading
import tkinter as tk
from tkinter import messagebox, ttk

COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
          '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
          '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5',
          '#c49c94', '#f7b6d2', '#525252', '#dbdb8d', '#9edae5']


class Viewer:
    def __init__(self, root, args, executable):
        self.root, self.args = root, args
        self.frames, self.data = [], None
        self.index, self.playing, self.closed = -1, True, False
        self.yaw, self.pitch = 0.65, 0.45
        self.events = queue.Queue()
        root.title('K-means • Phân cụm dữ liệu 2D / 3D')
        root.geometry('1050x780')
        toolbar = ttk.Frame(root, padding=10)
        toolbar.pack(fill='x')
        self.play_button = ttk.Button(toolbar, text='Tạm dừng', command=self.toggle)
        self.play_button.pack(side='left')
        ttk.Button(toolbar, text='Về đầu', command=self.restart).pack(side='left', padx=6)
        ttk.Button(toolbar, text='Bước tiếp', command=self.step).pack(side='left')
        ttk.Label(toolbar, text='Thời gian mỗi bước (ms)').pack(side='left', padx=(20, 5))
        self.delay = tk.IntVar(value=args.interval)
        ttk.Scale(toolbar, from_=100, to=2000, variable=self.delay).pack(side='left')
        self.status = tk.StringVar(value='Đang chạy C++…')
        ttk.Label(root, textvariable=self.status, padding=10).pack(fill='x')
        self.canvas = tk.Canvas(root, background='#f8fafc', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        ttk.Label(root, text='Chấm: điểm dữ liệu   •   Dấu X: tâm cụm   •   Xám: chưa gán cụm'
                  '   •   3D: kéo chuột trái để xoay', padding=10).pack()
        self.canvas.bind('<Configure>', lambda event: self.draw())
        self.canvas.bind('<Button-1>', self.start_drag)
        self.canvas.bind('<B1-Motion>', self.drag)
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.process = subprocess.Popen(
            [str(executable), '--trace', str(args.n), str(args.k), str(args.d),
             args.mode, str(args.threads), str(args.seed)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        threading.Thread(target=self.read, daemon=True).start()
        root.after(30, self.poll)
        root.after(args.interval, self.tick)

    def read(self):
        try:
            for line in self.process.stdout:
                self.events.put(json.loads(line))
            error = self.process.stderr.read()
            if self.process.wait() != 0:
                self.events.put({'error': error or 'Chạy C++ thất bại'})
        except Exception as error:
            self.events.put({'error': str(error)})

    def poll(self):
        if self.closed:
            return
        for _ in range(20):
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            if 'error' in event:
                self.playing = False
                self.status.set('Lỗi khi chạy C++')
                messagebox.showerror('K-means', event['error'])
            elif 'points' in event:
                self.data = event
                d = event['d']
                self.points = [event['points'][i:i+d] for i in range(0, len(event['points']), d)]
                lows = [min(p[j] for p in self.points) for j in range(d)]
                highs = [max(p[j] for p in self.points) for j in range(d)]
                self.origin = [(a+b)/2 for a, b in zip(lows, highs)]
                self.span = max(max(b-a for a, b in zip(lows, highs)), 1)
            else:
                self.frames.append(event)
                if self.index < 0:
                    self.index = 0
                    self.draw()
        self.root.after(30, self.poll)

    def toggle(self):
        self.playing = not self.playing
        self.play_button.configure(text='Tạm dừng' if self.playing else 'Tiếp tục')

    def restart(self):
        self.index = 0 if self.frames else -1
        self.draw()

    def step(self):
        self.playing = False
        self.play_button.configure(text='Tiếp tục')
        self.advance()

    def advance(self):
        if self.index + 1 < len(self.frames):
            self.index += 1
            self.draw()

    def tick(self):
        if self.closed:
            return
        if self.playing:
            self.advance()
        self.root.after(max(100, self.delay.get()), self.tick)

    def start_drag(self, event):
        self.mouse = (event.x, event.y)

    def drag(self, event):
        if self.args.d == 3:
            self.yaw += (event.x-self.mouse[0]) * 0.01
            self.pitch += (event.y-self.mouse[1]) * 0.01
            self.mouse = (event.x, event.y)
            self.draw()

    def project(self, point):
        values = [(v-o)/self.span for v, o in zip(point, self.origin)]
        x, y = values[:2]
        depth = 0
        if self.args.d == 3:
            z = values[2]
            x, depth = x*math.cos(self.yaw)-z*math.sin(self.yaw), x*math.sin(self.yaw)+z*math.cos(self.yaw)
            y, depth = y*math.cos(self.pitch)-depth*math.sin(self.pitch), y*math.sin(self.pitch)+depth*math.cos(self.pitch)
        scale = min(self.canvas.winfo_width()-220, self.canvas.winfo_height()-100) * 0.72
        return (self.canvas.winfo_width()-170)/2+x*scale, self.canvas.winfo_height()/2-y*scale, depth

    def draw(self):
        if self.data is None or self.index < 0:
            return
        canvas = self.canvas
        canvas.delete('all')
        frame, d = self.frames[self.index], self.args.d
        labels = frame['labels']
        state = 'Khởi tạo — chưa gán cụm' if frame['iteration'] == 0 else (
            'Đã hội tụ' if frame['converged'] else 'Đã gán nhãn và cập nhật tâm')
        if frame['iteration'] == 200 and not frame['converged']:
            state = 'Đạt giới hạn 200 vòng — chưa hội tụ'
        self.status.set(f"{d}D | N={self.args.n}, K={self.args.k} | {self.args.mode} | "
                        f"Vòng {frame['iteration']} | {state}")
        for j in range(d):
            a, b = self.origin.copy(), self.origin.copy()
            a[j] -= self.span*0.6
            b[j] += self.span*0.6
            x1, y1, _ = self.project(a)
            x2, y2, _ = self.project(b)
            canvas.create_line(x1, y1, x2, y2, fill='#94a3b8', arrow='last')
            canvas.create_text(x2+12, y2, text='XYZ'[j], fill='#475569')
        projected = [(self.project(p), label) for p, label in zip(self.points, labels)]
        for (x, y, depth), label in sorted(projected, key=lambda item: item[0][2]):
            color = COLORS[label] if label >= 0 else '#94a3b8'
            canvas.create_oval(x-3, y-3, x+3, y+3, fill=color, outline='')
        for c in range(self.args.k):
            x, y, _ = self.project(frame['centers'][c*d:(c+1)*d])
            for dx in [-1, 1]:
                canvas.create_line(x-7, y-dx*7, x+7, y+dx*7, fill='white', width=7)
                canvas.create_line(x-7, y-dx*7, x+7, y+dx*7, fill=COLORS[c], width=3)
            canvas.create_text(x+12, y-12, text=f'C{c+1}', fill='#0f172a')
            lx, ly = canvas.winfo_width()-150, 25+c*25
            canvas.create_rectangle(lx, ly-5, lx+10, ly+5, fill=COLORS[c], outline='')
            canvas.create_text(lx+18, ly, anchor='w', text=f'Cụm {c+1}: {labels.count(c)}')

    def close(self):
        self.closed = True
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description='Hiển thị từng vòng K-means C++ bằng màu cụm.')
    parser.add_argument('--n', type=int, default=600)
    parser.add_argument('--k', type=int, default=4)
    parser.add_argument('--d', type=int, choices=[2, 3], default=2)
    parser.add_argument('--mode', choices=['serial', 'assign', 'split', 'critical', 'merge'], default='merge')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--interval', type=int, default=650)
    args = parser.parse_args()
    if not (1 <= args.k <= min(args.n, 20) and args.n <= 10000 and 1 <= args.threads <= 256 and args.interval >= 100):
        parser.error('Cần 1 <= K <= min(N, 20), N <= 10000, threads=1..256, interval >= 100 ms')
    folder = Path(__file__).resolve().parent
    executable = folder / 'kmeans.exe'
    source = folder / 'kmeans.cpp'
    if not executable.exists() or executable.stat().st_mtime < source.stat().st_mtime:
        print('Đang biên dịch kmeans.cpp…', flush=True)
        try:
            subprocess.run(['g++', '-std=c++17', '-O3', '-fopenmp', '-Wall', '-Wextra',
                            str(source), '-o', str(executable)], check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            parser.exit(1, f'Không thể biên dịch. Kiểm tra g++ trong PATH.\n{error}\n')
    root = tk.Tk()
    Viewer(root, args, executable)
    root.mainloop()


if __name__ == '__main__':
    main()
# giao diện thì nên có cả 2 quá trình tuần tự và song song đồng thời.