"""Native Tkinter viewer. Uses exactly the same simulation stepping as experiment.py."""
import tkinter as tk
from tkinter import ttk
import time, traceback
from collections import deque
import math
from experiment import make_agent, patterns

class Viewer:
    def __init__(self,root):
        self.root=root; root.title('Structural agent | interactive simulation'); root.geometry('1250x760'); root.minsize(800,500)
        top=ttk.Frame(root,padding=10); top.pack(fill='x')
        self.paused=False; self.speed=tk.StringVar(value='1x'); self.status=tk.StringVar(); self.show_rays=tk.BooleanVar(value=True)
        self.pause_button=ttk.Button(top,text='Pause',command=self.toggle); self.pause_button.pack(side='left')
        ttk.Button(top,text='Reset',command=self.reset).pack(side='left',padx=8)
        ttk.Label(top,text='Speed:').pack(side='left'); ttk.Combobox(top,textvariable=self.speed,values=['1x','2x','4x','Max'],width=5,state='readonly').pack(side='left',padx=5)
        ttk.Checkbutton(top,text='View rays',variable=self.show_rays).pack(side='left',padx=12)
        ttk.Label(top,textvariable=self.status).pack(side='left',padx=10)
        body=ttk.Frame(root); body.pack(fill='both',expand=True)
        self.left=tk.Canvas(body,bg='#ffffff',highlightthickness=0); self.left.pack(side='left',fill='both',expand=True,padx=(8,4),pady=8)
        self.right=tk.Canvas(body,bg='#f6f7fa',highlightthickness=0); self.right.pack(side='left',fill='both',expand=True,padx=(4,8),pady=8)
        ttk.Label(root,text='Left: physical environment, trajectory and view rays.  Right: actual signed field supplied to motion controller (blue attraction, red repulsion).',padding=8).pack(fill='x')
        self.reset(); root.after(10,self.loop)
    def reset(self):
        self.env,self.agent=make_agent(20261127); self.trail=deque(maxlen=4000); self.trail.append(tuple(self.agent.coordinates)); self.steps=0; self.paused=False; self.pause_button.configure(text='Pause')
    def toggle(self):
        self.paused=not self.paused; self.pause_button.configure(text='Resume' if self.paused else 'Pause')
    def transform(self,c):
        w=max(c.winfo_width(),10); h=max(c.winfo_height(),10); sx,sy=self.env.size
        scale=max(1,min((w-52)/sx,(h-70)/sy)); ox=(w-sx*scale)/2; oy=40+(h-60-sy*scale)/2
        return lambda p:(ox+p[0]*scale,oy+p[1]*scale),scale
    def draw(self):
        a=self.agent
        for c,title in ((self.left,'Environment'),(self.right,'Cognitive spatial field')):
            c.delete('all'); c.create_text(14,15,text=title,anchor='w',font=('Segoe UI',12,'bold'),fill='#263247')
            f,s=self.transform(c)
            if c is self.right and hasattr(a.STM,'last_controller_input'):
                X,Y,Z,mask=a.STM.last_controller_input
                # Controller inputs are relative to the agent; convert to world for the display only.
                for x,y,z in zip(X.ravel(),Y.ravel(),Z.ravel()):
                    if abs(z)<.01: continue
                    px,py=f((x+a.coordinates[0],y+a.coordinates[1])); q=min(1.,abs(float(z))); k=int(245-145*q)
                    color=f'#{k:02x}{k:02x}f5' if z<0 else f'#f5{k:02x}{k:02x}'
                    d=.25*s; c.create_rectangle(px-d,py-d,px+d,py+d,fill=color,outline='')
            for p,q in self.env.borders: c.create_line(*f(p),*f(q),fill='#263247',width=2)
            for e in self.env.elements:
                if e is a: continue
                coords=[v for p in e.hitbox for v in f(p)]; c.create_polygon(*coords,fill='#6b7280',outline='black')
            if c is self.left:
                if len(self.trail)>1: c.create_line(*[v for p in self.trail for v in f(p)],fill='#9ca3af',width=1)
                if self.show_rays.get():
                    for ang,label,p in getattr(a,'last_rays',[]): c.create_line(*f(a.coordinates),*f(p),fill='#b7d7e7')
            x,y=f(a.coordinates); d=max(4,a.radius*s); c.create_oval(x-d,y-d,x+d,y+d,fill='#1d4ed8',outline='#172554',width=2)
            theta=math.radians(a.heading); c.create_line(x,y,x+.55*s*math.cos(theta),y+.55*s*math.sin(theta),fill='#0f766e',width=3,arrow='last')
            theta=math.radians(a.controls[0]); c.create_line(x,y,x+.38*s*math.cos(theta),y+.38*s*math.sin(theta),fill='#b45309',width=2,arrow='last')
        ps=patterns(a.LTM); ns=sum(len(p.activation_selection)+len(p.deactivation_selection) for p in ps)
        self.status.set(f'{self.steps/30:.1f} s | {self.steps} steps | {len(ps)} patterns | {ns} condition-sets')
    def loop(self):
        t0=time.monotonic()
        try:
            if not self.paused:
                n={'1x':1,'2x':2,'4x':4,'Max':5}[self.speed.get()]
                for _ in range(n):
                    self.env.update(); self.steps+=1; t=self.agent.STM.encoder-1
                    self.agent.LTM.point_memory.pop(t-30,None); self.agent.LTM.instance_buffer.pop(t-1,None)
                    if self.steps%3==0: self.trail.append(tuple(self.agent.coordinates))
            self.draw()
        except Exception as e:
            traceback.print_exc(); self.paused=True; self.pause_button.configure(text='Resume'); self.status.set(f'Error: {e} (see console)')
        delay=1 if self.speed.get()=='Max' and not self.paused else max(1,round(33-(time.monotonic()-t0)*1000))
        self.root.after(delay,self.loop)
if __name__=='__main__':
    root=tk.Tk(); Viewer(root); root.mainloop()
