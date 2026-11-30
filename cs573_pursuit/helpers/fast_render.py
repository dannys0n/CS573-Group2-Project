"""Draw lightweight simulation videos directly into BGR frames and stream to FFmpeg.

This module deliberately has no RL dependencies, enabling isolated rendering tests.
"""
from pathlib import Path
import subprocess
import tempfile
import cv2
import imageio_ffmpeg
import numpy as np


class EncodingError(RuntimeError):
    """FFmpeg failed while encoding a scenario."""


def encoder_args(encoder):
    """Consistent encoding parameters for independently concatenated clips."""
    if encoder == 'libx264':
        quality = ['-preset', 'ultrafast', '-crf', '23']
    elif encoder == 'h264_nvenc':
        quality = ['-preset', 'p4', '-cq', '23']
    else:
        raise ValueError(f'Unknown encoder: {encoder}')
    return ['-c:v', encoder, *quality, '-pix_fmt', 'yuv420p', '-threads', '1']


def capture_cutoff(trajectories):
    """Last successful capture index; zero if no policy ever captures.

    Outcomes come from complete rollouts, never from a shortened simulation.
    """
    return max((len(path) - 1 for _, result, path in trajectories
                if result['captured']), default=0)


def frame_status(result, path_length, frame_index, cutoff, dt):
    """Return panel label and outcome, distinguishing omitted time from actual time."""
    i = min(frame_index, path_length - 1)
    if i == path_length - 1:
        state = 'Captured' if result['captured'] else 'Timed out'
        return f'{i*dt:.2f} s | {state}', state
    if frame_index == cutoff and not result['captured']:
        return f'{i*dt:.2f} s | Timeout at {(path_length-1)*dt:.2f} s*', 'Timed out'
    return f'{i*dt:.2f} s | Chasing', 'Chasing'


def render_trajectories(trajectories, behavior, seed, output, *, dt, capture_radius,
                        speed=4, fps=20, dpi=110, encoder='libx264'):
    """Render recorded trajectories; all four panels share the same time axis.

    BGR frames are streamed instead of allocating an entire video in memory.
    Finished agents remain frozen with their final outcome visible. Accelerated playback shows the timeout-only tail at 16x. Real-time playback stays at 1x.
    """
    cv2.setNumThreads(1)
    width, height = 13*dpi, 4*dpi
    if dpi < 40 or dpi % 2 or fps < 1 or speed < 1 or not trajectories:
        raise ValueError('Use even DPI >= 40, positive fps and speed, and nonempty paths.')
    if any(len(path) == 0 for _, _, path in trajectories):
        raise ValueError('Empty trajectory')
    last = max(len(path)-1 for _, _, path in trajectories)
    fast_from = last if speed == 1 else capture_cutoff(trajectories)
    canvas = np.full((height, width, 3), 250, dtype=np.uint8)
    scale = dpi / 110
    font = cv2.FONT_HERSHEY_SIMPLEX
    dark, muted = (37, 42, 48), (110, 115, 120)
    pursuer, evader = (200, 103, 29), (35, 114, 225)
    thickness = max(1, round(scale))
    def text(frame, label, x, y, size=.48, color=dark, centered=False):
        """Draw scaled, antialiased text; optionally align at its center."""
        size *= scale
        if centered:
            x -= cv2.getTextSize(label, font, size, thickness)[0][0]//2
        cv2.putText(frame, label, (int(x), int(y)), font, size, color,
                    thickness, cv2.LINE_AA)
    text(canvas, f'{behavior} evader | seed {seed}',
         width//2, round(25*scale), .64, centered=True)
    text(canvas, 'Pursuer (blue)    Evader (orange)    Capture radius 0.030 world units',
         width//2, round(43*scale), .43, centered=True)
    panels = []
    panel_width = width / len(trajectories)
    side = int(min(panel_width-28*scale, height-125*scale))
    top = round(77*scale)
    for j, (name, result, path) in enumerate(trajectories):
        center = round((j+.5)*panel_width)
        left = center-side//2
        text(canvas, name, center, round(65*scale), .58, centered=True)
        cv2.rectangle(canvas, (left, top), (left+side, top+side), (255,255,255), -1)
        for fraction in (.25,.5,.75):
            offset = round(side*fraction)
            cv2.line(canvas,(left+offset,top),(left+offset,top+side),(235,235,235),1)
            cv2.line(canvas,(left,top+offset),(left+side,top+offset),(235,235,235),1)
        cv2.rectangle(canvas,(left,top),(left+side,top+side),(154,160,166),1)
        points = np.asarray(path, dtype=float).reshape(-1, 2, 2)
        pixels = np.empty_like(points, dtype=np.int32)
        pixels[:,:,0] = np.rint(left+side*points[:,:,0]).astype(np.int32)
        pixels[:,:,1] = np.rint(top+side*(1-points[:,:,1])).astype(np.int32)
        panels.append((center, result, pixels))
    stride = speed/(fps*dt)
    indices = np.minimum(np.rint(np.arange(0,fast_from+1,stride)).astype(int),fast_from).tolist()
    if fast_from < last:
        indices.extend(np.rint(np.arange(fast_from, last, 16/(fps*dt))).astype(int).tolist())
        indices = list(dict.fromkeys(indices))
    if indices[-1] != last:
        indices.append(last)
    # Keep one second of the final outcome visible.
    indices += [last]*fps
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner','-loglevel','error',
               '-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{width}x{height}',
               '-r',str(fps),'-i','pipe:0','-an',*encoder_args(encoder),str(output)]
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
        try:
            for frame_index in indices:
                frame = canvas.copy()
                for center, result, pixels in panels:
                    i = min(frame_index, len(pixels)-1)
                    trail = pixels[max(0,i-60):i+1]
                    for k, color in enumerate((pursuer,evader)):
                        cv2.polylines(frame,[np.ascontiguousarray(trail[:,k])],False,color,
                                      max(1,round(2*scale)),cv2.LINE_AA)
                        cv2.circle(frame,tuple(pixels[i,k]),max(3,round(5*scale)),color,-1,cv2.LINE_AA)
                    cv2.circle(frame,tuple(pixels[i,1]),max(1,round(side*capture_radius)),evader,1,cv2.LINE_AA)
                    label, state = frame_status(result, len(pixels), frame_index, last, dt)
                    hit = result.get("evader_first_hit")
                    if hit is not None and i >= hit:
                        label += " | Wall hit"
                    color = (40,130,35) if state=='Captured' else (50,55,185) if state=='Timed out' else muted
                    text(frame,label,center,top+side+round(22*scale),
                         .39 if label.endswith('*') else .5,color,True)
                playback = 16 if fast_from < last and frame_index >= fast_from else speed
                text(frame, f'{playback}x playback', width//2, height-round(9*scale),
                     .45, centered=True)
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise BrokenPipeError('FFmpeg returned a nonzero status')
        except BrokenPipeError as exc:
            proc.wait()
            errors.seek(0)
            raise EncodingError(errors.read().decode(errors='replace')) from exc
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass

