"""Run metrics logger (no ROS): ~/skyscraper_runs/<timestamp>/{metrics.csv,summary.json,*.png}."""

import csv
import json
import os
import time
from datetime import datetime

BLOCK_FIELDS = [
    'phase', 'block_idx', 'layer', 'slot', 'color', 'pick_attempts', 'pick_success',
    'target_x', 'target_y', 'target_z', 'verify_status', 'xy_err_mm',
    'height_err_mm', 'yaw_err_deg', 'time_sec',
]


class RunLogger:
    def __init__(self, runs_dir='~/skyscraper_runs', tag=''):
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        name = stamp + (f'_{tag}' if tag else '')
        self.dir = os.path.join(os.path.expanduser(runs_dir), name)
        os.makedirs(self.dir, exist_ok=True)
        self.csv_path = os.path.join(self.dir, 'metrics.csv')
        with open(self.csv_path, 'w', newline='') as f:
            csv.DictWriter(f, fieldnames=BLOCK_FIELDS).writeheader()
        self.rows = []
        self.summary = {'started': stamp}
        self.t0 = time.time()

    def log_block(self, **row):
        row = {k: row.get(k, '') for k in BLOCK_FIELDS}
        for k, v in row.items():
            if isinstance(v, float):
                row[k] = round(v, 4)
        self.rows.append(row)
        with open(self.csv_path, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=BLOCK_FIELDS).writerow(row)

    def set(self, **kv):
        self.summary.update(kv)
        self.write_summary()

    def write_summary(self):
        s = dict(self.summary)
        build = [r for r in self.rows if r['phase'] == 'build']
        if build:
            ok = [r for r in build if r['verify_status'] == 'ok']
            errs = [r['xy_err_mm'] for r in build if r['xy_err_mm'] not in ('', None)]
            s['blocks_attempted'] = len(build)
            s['blocks_ok'] = len(ok)
            s['placement_success_rate'] = len(ok) / len(build)
            s['pick_attempts_total'] = sum(int(r['pick_attempts'] or 0) for r in build)
            s['mean_xy_err_mm'] = sum(errs) / len(errs) if errs else None
            s['max_xy_err_mm'] = max(errs) if errs else None
            times = [r['time_sec'] for r in build if r['time_sec'] not in ('', None)]
            s['mean_time_per_block_sec'] = sum(times) / len(times) if times else None
        s['elapsed_sec'] = round(time.time() - self.t0, 1)
        with open(os.path.join(self.dir, 'summary.json'), 'w') as f:
            json.dump(s, f, indent=2)

    def save_image(self, name, bgr_image):
        if bgr_image is None:
            return None
        import cv2
        path = os.path.join(self.dir, name)
        cv2.imwrite(path, bgr_image)
        return path


def save_last_tower(runs_dir, center_xy, table_z, tower_yaw):
    """Remember where the tower is so demolish-only mode works with the tape covered."""
    path = os.path.join(os.path.expanduser(runs_dir), 'last_tower.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump({'center_xy': list(center_xy), 'table_z': table_z,
                   'tower_yaw': tower_yaw, 'time': time.time()}, f)


def load_last_tower(runs_dir):
    path = os.path.join(os.path.expanduser(runs_dir), 'last_tower.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)
