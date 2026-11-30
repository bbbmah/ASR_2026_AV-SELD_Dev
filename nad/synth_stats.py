"""
synth_stats.py -- 학습/평가 데이터 통계 (RESULT_04.md 0번, 합성 노트북 검증 칸에서 같은 계산을 쓴다). numpy, pandas, soundfile 만 쓴다.

통계 (모두 100ms 라벨 프레임 기준)
 (a) 클래스별 이벤트 수, 활성 프레임 수
     이벤트 = 한 녹음(클립) 안에서 같은 (클래스, source) 가 이어진 프레임 묶음. 0.5초(5프레임) 이하로 끊긴 것은 한 이벤트로 본다.
     활성 프레임 = 그 클래스가 하나 이상 있는 프레임 수(같은 클래스 2개여도 1프레임).
 (b) 프레임당 동시 활성 소리 수(라벨 행 수) 분포: 0개, 1개, 2개, 3개 이상. '활성 프레임 중' 비율도 낸다.
 (c) 클래스별 활성 프레임의 평균 RMS 에너지(dBFS): W 채널(= 스테레오 클립의 (L+R)/2)의 100ms 프레임 에너지를 평균해 dB 로.
     '단독' = 그 프레임에 그 클래스 하나만 활성인 경우. '배경' = 활성 소리가 없는 프레임.
"""
import numpy as np
import pandas as pd

NC = 13
HOP = 2400                     # 24kHz x 100ms
GAP = 5                        # 이 프레임 수 이하로 끊기면 한 이벤트


def frame_energy(w, n_frames):
    """W (N,) float -> (n_frames,) 프레임 평균 제곱"""
    n = min(n_frames, len(w) // HOP)
    e = np.zeros(n_frames)
    e[:n] = (w[:n * HOP].reshape(n, HOP).astype(np.float64) ** 2).mean(1)
    return e, n


class Acc:
    def __init__(self):
        self.events = np.zeros(NC, int)
        self.frames = np.zeros(NC, int)
        self.poly = np.zeros(4, int)            # 0, 1, 2, 3+
        self.e_all = np.zeros(NC); self.n_all = np.zeros(NC, int)
        self.e_solo = np.zeros(NC); self.n_solo = np.zeros(NC, int)
        self.e_bg = 0.0; self.n_bg = 0
        self.n_items = 0; self.items_poly = np.zeros(4, int)   # 라벨 행(소리) 기준 폴리포니
        self.total_frames = 0

    def add(self, lab, n_frames, w=None):
        """lab: DataFrame(frame, class, source), n_frames: 이 녹음/클립의 프레임 수, w: W 채널 (N,) 또는 None"""
        lab = lab[(lab['frame'] >= 0) & (lab['frame'] < n_frames)]
        fr, cl, src = lab['frame'].values.astype(int), lab['class'].values.astype(int), lab['source'].values.astype(int)
        for (c, s), g in pd.DataFrame(dict(f=fr, c=cl, s=src)).groupby(['c', 's']):
            f = np.sort(np.unique(g['f'].values))
            self.events[c] += 1 + int((np.diff(f) > GAP + 1).sum())
        act = np.zeros((n_frames, NC), bool)
        act[fr, cl] = True
        self.frames += act.sum(0)
        cnt = np.bincount(fr, minlength=n_frames)[:n_frames]
        self.poly += np.bincount(np.minimum(cnt, 3), minlength=4)
        self.items_poly += np.bincount(np.minimum(cnt[fr], 3), minlength=4)
        self.n_items += len(fr)
        self.total_frames += n_frames
        if w is not None:
            e, n = frame_energy(w, n_frames)
            ok = np.arange(n_frames) < n
            solo = act.sum(1) == 1
            for c in range(NC):
                m = act[:, c] & ok
                self.e_all[c] += e[m].sum(); self.n_all[c] += m.sum()
                m2 = m & solo & (cnt == 1)
                self.e_solo[c] += e[m2].sum(); self.n_solo[c] += m2.sum()
            m = (cnt == 0) & ok
            self.e_bg += e[m].sum(); self.n_bg += m.sum()

    def result(self):
        db = lambda e, n: (10 * np.log10(e / n + 1e-20)) if n else None
        active = self.poly[1:].sum()
        return dict(
            events=self.events.tolist(), frames=self.frames.tolist(), total_frames=int(self.total_frames),
            poly=self.poly.tolist(), poly_active_pct=[float(x / max(active, 1) * 100) for x in self.poly[1:]],
            poly_items_pct=[float(x / max(self.n_items, 1) * 100) for x in self.items_poly[1:]],
            rms_db=[db(self.e_all[c], self.n_all[c]) for c in range(NC)], rms_n=self.n_all.tolist(),
            rms_solo_db=[db(self.e_solo[c], self.n_solo[c]) for c in range(NC)], rms_solo_n=self.n_solo.tolist(),
            rms_bg_db=db(self.e_bg, self.n_bg), rms_bg_n=int(self.n_bg))


def read_starss_csv(path):
    """STARSS23 형식(헤더 없음: frame, class, source, azimuth, elevation, distance) -> DataFrame"""
    return pd.read_csv(path, header=None, names=['frame', 'class', 'source', 'azimuth', 'elevation', 'distance'])


def tables(res, names, title=''):
    """res: {이름: result()} -> 마크다운 줄 목록"""
    L = []
    L += [f'**(a) 클래스별 이벤트 수 / 활성 프레임 수{title}**', '',
          '| 클래스 | ' + ' | '.join(f'{n} 이벤트 | {n} 프레임 (%)' for n in names) + ' |',
          '|---|' + '---|---|' * len(names)]
    for c in range(NC):
        cells = []
        for n in names:
            r = res[n]; tf = sum(r['frames'])
            cells += [str(r['events'][c]), f"{r['frames'][c]} ({r['frames'][c] / max(tf, 1) * 100:.1f})"]
        L.append(f'| {c} | ' + ' | '.join(cells) + ' |')
    L.append('| 합 | ' + ' | '.join(f"{sum(res[n]['events'])} | {sum(res[n]['frames'])}" for n in names) + ' |')
    L += ['', f'**(b) 프레임당 동시 활성 소리 수{title}** (프레임 수, 괄호 = 활성 프레임 중 %; 마지막 열 = 소리(라벨 행) 기준 2개 이상 %)', '',
          '| 데이터 | 전체 프레임 | 0개 | 1개 | 2개 | 3개 이상 | 2개 이상 (활성 프레임 중) | 2개 이상 (소리 기준) |',
          '|---|---|---|---|---|---|---|---|']
    for n in names:
        r = res[n]; p, q = r['poly'], r['poly_active_pct']
        L.append(f"| {n} | {r['total_frames']} | {p[0]} | {p[1]} ({q[0]:.1f}) | {p[2]} ({q[1]:.1f}) | {p[3]} ({q[2]:.1f}) | "
                 f"{q[1] + q[2]:.1f} | {sum(r['poly_items_pct'][1:]):.1f} |")
    if any(res[n]['rms_bg_n'] or any(res[n]['rms_n']) for n in names):
        f = lambda v: '–' if v is None else f'{v:.1f}'
        L += ['', f'**(c) 클래스별 활성 프레임 평균 RMS (dBFS, W 채널){title}** (전체 / 단독, 괄호 = 단독 프레임 수)', '',
              '| 클래스 | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
        for c in range(NC):
            L.append(f'| {c} | ' + ' | '.join(f"{f(res[n]['rms_db'][c])} / {f(res[n]['rms_solo_db'][c])} ({res[n]['rms_solo_n'][c]})" for n in names) + ' |')
        L.append('| 배경(활성 없음) | ' + ' | '.join(f"{f(res[n]['rms_bg_db'])} ({res[n]['rms_bg_n']})" for n in names) + ' |')
    return L
