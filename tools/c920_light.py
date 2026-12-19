#!/usr/bin/env python3
"""Linux C920 lighting trial. Python standard library + ffmpeg, v4l2-ctl. ffplay optional."""
import argparse, csv, datetime, math, os, re, shutil, signal, subprocess as sp
import sys, threading, time
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description="C920の動画・画面中央の明るさ・露出・ゲインを記録")
    p.add_argument('--device', default='/dev/video0')
    p.add_argument('--seconds', type=int, default=60)
    p.add_argument('--no-preview',action='store_true')
    p.add_argument('--test',action='store_true',help='カメラを使わずテスト映像で動作確認')
    a = p.parse_args()
    if a.seconds < 1: p.error('秒数は正の整数で指定してください')
    os.umask(0o077)
    if not shutil.which('ffmpeg'): sys.exit('ffmpeg が見つかりません。')
    if not a.test and not Path(a.device).exists():
        sys.exit(f'{a.device} が見つかりません。実機で v4l2-ctl --list-devices を確認してください。')
    out = Path.home()/'dark_camera_test'/datetime.datetime.now().strftime(('demo_' if a.test else 'video_')+'%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, mode=0o700)
    print('保存先',out,flush=True)
    has_ctl = not a.test and shutil.which('v4l2-ctl')
    def controls(full=False):
        if not has_ctl: return ''
        try:
            return sp.run(['v4l2-ctl','-d',a.device,'--all' if full else '--list-ctrls'],
                          capture_output=True,text=True,timeout=1).stdout
        except (OSError,sp.TimeoutExpired): return ''
    settings = controls(True)
    (out/'before.txt').write_text(settings)
    if not a.test and not settings: print('設定値の取得不可。露出・ゲイン欄は空欄で録画します。')
    for line in settings.splitlines():
        if 'Card type' in line: print(line.strip())
    if not a.test and 'Card type' in settings and 'C920' not in settings.upper():
        print('注意　C920以外のカメラです。デバイス名を確認してください。')
    preview = not a.no_preview and (os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY')) and shutil.which('ffplay')
    # First stream keeps the camera's MJPEG packets and timing. Second stream
    # measures the centre half width/height before drawing the preview outline.
    src = (['-re','-f','lavfi','-i','testsrc2=size=640x480:rate=15','-c:v','mjpeg','-threads','1']
           if a.test else ['-f','v4l2','-input_format','mjpeg','-video_size','640x480','-framerate','30',
                           '-i',a.device,'-c:v','copy'])
    base=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-n','-filter_threads','1']
    common=['-map','0:v:0','-an','-t',str(a.seconds)]
    filt=('fps=5,crop=320:240:160:120,scale=in_range=auto:out_range=full,format=yuvj420p,'
          r"signalstats,metadata=mode=print:key=lavfi.signalstats.YAVG:file='pipe\:1':direct=1")
    cmd=base+src+common+[str(out/'camera.mkv')]+common+['-vf',filt,'-f','null','-']
    if preview:
        cmd+=common+['-vf','fps=10,drawbox=x=160:y=120:w=320:h=240:color=lime:t=2',
                     '-pix_fmt','yuv420p','-f','rawvideo','-threads','1','pipe:PREVIEW']
    print(f'自動録画 {a.seconds} 秒。終了はこのターミナルで Ctrl+C または q と Enter。')
    print('照度計の値は数字と Enter で記録。照明を変えたら m と Enter で目印を追加。')
    print('中央の明るさは画像の平均 Y 値 (0～255)。自動露出で変化します。lx は照度計の手入力のみ。')
    player=None
    def start(show):
        nonlocal player
        if show:
            rd,wr=os.pipe()
            try:
                player=sp.Popen(['ffplay','-hide_banner','-loglevel','error','-window_title',
                    'REC - centre measurement | stop in terminal','-autoexit','-f','rawvideo',
                    '-pixel_format','yuv420p','-video_size','640x480','-framerate','10','-i','pipe:0'],
                    stdin=rd,stdout=sp.DEVNULL,stderr=sp.DEVNULL,start_new_session=True)
                # Forward preview bytes asynchronously so closing the player never stops capture.
                os.close(rd)
                rd=-1
                pipe_read,pipe_write=os.pipe()
                def forward():
                    with os.fdopen(pipe_read,'rb',buffering=0) as srcfile, os.fdopen(wr,'wb',buffering=0) as dest:
                        alive=True
                        while True:
                            block=srcfile.read(65536)
                            if not block: break
                            if alive:
                                try: dest.write(block)
                                except BrokenPipeError: alive=False
                threading.Thread(target=forward,daemon=True).start()
                try:
                    return sp.Popen(cmd[:-1]+[f'pipe:{pipe_write}'],pass_fds=(pipe_write,),
                                    stdout=sp.PIPE,stderr=err,text=True,start_new_session=True)
                finally: os.close(pipe_write)
            finally:
                if rd>=0: os.close(rd)
        print('プレビューなしで録画します。')
        return sp.Popen(cmd,stdout=sp.PIPE,stderr=err,text=True,start_new_session=True)
    stop=threading.Event()
    def inputs():
        for s in sys.stdin:
            s=s.strip()
            if s.lower()=='q':
                stop.set()
                break
            if s.lower()=='m': markers.append(('mark',''))
            else:
                try:
                    val=float(s)
                    if not math.isfinite(val) or val<0: raise ValueError
                    markers.append(('meter',val))
                except ValueError: print('例　5.2 と Enter で照度を記録、m で目印、q で終了。')
    from collections import deque
    markers=deque()
    rows=0
    latest=None
    started=time.monotonic()
    with (out/'ffmpeg.log').open('w') as err,(out/'light.csv').open('w',newline='') as log:
        w=csv.writer(log)
        w.writerow(['video_s','local_time','center_Y_0_255','exposure_100us','gain','event','meter_lux'])
        log.flush()
        proc=start(preview)
        def watch():
            while proc.poll() is None:
                timed_out=time.monotonic()-started>a.seconds+12
                if stop.wait(.2) or timed_out:
                    try:
                        proc.send_signal(signal.SIGINT)
                        proc.wait(timeout=4)
                    except sp.TimeoutExpired: proc.kill()
                    return
        threading.Thread(target=watch,daemon=True).start()
        signal.signal(signal.SIGINT,lambda *_: stop.set())
        signal.signal(signal.SIGTERM,lambda *_: stop.set())
        threading.Thread(target=inputs,daemon=True).start()
        next_record=0
        for line in proc.stdout:
            if 'pts_time:' in line:
                latest=float(line.split('pts_time:')[-1].strip().split()[0])
                if latest>=a.seconds: latest=None
            elif 'YAVG=' in line and latest is not None:
                if latest+1e-5<next_record and not markers: continue
                y=float(line.split('YAVG=')[1])
                if latest>=next_record: next_record=int(latest)+1
                now=datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
                state=controls()
                def read(name):
                    found=re.search(r'^\s*'+name+r'\s+.*?\bvalue=(-?\d+)',state,re.M)
                    return found.group(1) if found else ''
                exp=read('exposure_time_absolute') or read('exposure_absolute')
                gain=read('gain')
                event,lx=markers.popleft() if markers else ('','')
                w.writerow([latest,now,round(y,2),exp,gain,event,lx])
                log.flush()
                rows+=1
                msg=f'  照度計 {lx} lx' if event=='meter' else ('  ◆ 切替' if event else '')
                print(f'録画 {latest:5.1f}秒 | 中央 {y:5.1f}/255 | 露出 {exp or "-"} | ゲイン {gain or "-"}{msg}',flush=True)
        rc=proc.wait()
    if player:
        try: player.wait(timeout=2)
        except sp.TimeoutExpired: player.terminate()
    if not rows or (rc and not stop.is_set()) or not (out/'camera.mkv').stat().st_size:
        print((out/'ffmpeg.log').read_text()[-1400:])
        sys.exit('録画が完了しませんでした。カメラの使用状況は fuser -v '+a.device+' で確認できます。')
    print(f'保存完了　{rows}行　{out}/camera.mkv と light.csv')
if __name__=='__main__': main()
